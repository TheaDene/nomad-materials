"""Conventional cell per entry: NOMAD's, else MatID's (no network)."""
import json

import numpy as np
import pytest

pytest.importorskip("matid")
pytest.importorskip("nomad")
from ase.build import bulk  # noqa: E402

from nomad_materials.data_processing.materials_db import pipeline  # noqa: E402
from nomad_materials.data_processing.materials_db.material_ids import (  # noqa: E402
    cell_method,
)
from nomad_materials.data_processing.materials_db.nomad_data import (  # noqa: E402
    conventional_from_system,
    parse_system_hit,
)


def atoms_dict(atoms, periodic=True):
    return {"labels": atoms.get_chemical_symbols(),
            "positions": (atoms.positions * 1e-10).tolist(),
            "lattice_vectors": (np.asarray(atoms.cell) * 1e-10).tolist(),
            "periodic": [periodic] * 3}


def nomad_hit(eid, a=5.43):
    at = bulk("Si", "diamond", a=a, cubic=True)
    return {"entry_id": eid, "archive": {"metadata": {"entry_id": eid}, "results": {
        "material": {"material_id": "Q", "elements": ["Si"]},
        "properties": {"structures": {"structure_conventional": {
            "lattice_vectors": (np.asarray(at.cell) * 1e-10).tolist(),
            "cartesian_site_positions": (at.positions * 1e-10).tolist(),
            "species_at_sites": at.get_chemical_symbols()}}}}}}


def no_cell_hit(eid):
    return {"entry_id": eid, "archive": {"metadata": {"entry_id": eid}, "results": {
        "material": {"material_id": "Q", "elements": ["Si"]},
        "properties": {"structures": {"structure_original": {}}}}}}


def system_hit(eid, systems):
    return {"entry_id": eid, "archive": {
        "metadata": {"entry_id": eid},
        "results": {"material": {"material_id": "Q", "elements": ["Si"]}},
        "run": [{"system": systems}]}}


# --------------------------------------------------------------------------- #
def test_matid_cell_is_the_conventional_cell_of_the_representative_system():
    prim = bulk("Si", "diamond", a=5.43)                      # 2-atom primitive cell
    conv, reason = conventional_from_system(atoms_dict(prim))
    assert reason == ""
    assert len(conv["symbols"]) == 8
    np.testing.assert_allclose(conv["cellpar"], [5.43] * 3 + [90] * 3, atol=1e-6)
    assert conv["matid_symmetry"]["space_group_number"] == 227

    # the representative system, not the last one, is used
    hit = system_hit("e", [
        {"is_representative": True, "atoms": atoms_dict(prim)},
        {"is_representative": False, "atoms": atoms_dict(bulk("Cu", "fcc", a=3.6))}])
    rec, _ = parse_system_hit(hit)
    assert set(rec["symbols"]) == {"Si"}


def test_non_periodic_system_fails_with_a_reason():
    conv, reason = conventional_from_system(atoms_dict(bulk("Si"), periodic=False))
    assert conv is None and reason == "run.system is not periodic in 3D"


class Fake:
    """n1, n2: NOMAD cells; m1: MatID from its representative system;
    bad: no NOMAD cell, system not periodic."""

    def __init__(self):
        self.archive_calls, self.system_calls = [], []

    def fetch(self, ids):
        self.archive_calls.append(list(ids))
        return [nomad_hit(e) if e.startswith("n") else no_cell_hit(e) for e in ids]

    def fetch_system(self, ids):
        self.system_calls.append(list(ids))
        prim = bulk("Si", "diamond", a=5.44)
        return [system_hit(e, [{"is_representative": True,
                                "atoms": atoms_dict(prim, periodic=e != "bad")}])
                for e in ids]


def _fetch(tmp_path, fake, ids=("n1", "n2", "m1", "bad")):
    stats = {}
    records, missing = pipeline.fetch_entries(
        fake.fetch, list(ids), tmp_path / "entries.jsonl", log=lambda m: None,
        fetch_system=fake.fetch_system, stats=stats)
    return records, missing, stats


def test_every_entry_gets_a_cell_from_nomad_or_matid(tmp_path):
    fake = Fake()
    records, missing, stats = _fetch(tmp_path, fake)
    assert {e: pipeline.cell_source(r) for e, r in records.items()} == {
        "n1": "nomad", "n2": "nomad", "m1": "matid"}
    assert records["m1"]["matid_method"] == cell_method()
    np.testing.assert_allclose(records["m1"]["cellpar"][:3], [5.44] * 3, atol=1e-6)
    assert missing == {"no NOMAD conventional cell; run.system is not periodic in 3D": 1}
    assert stats["cells"] == {"nomad": 2, "matid": 1, "failed": 1}
    assert stats["n_matid_computed"] == 1
    assert fake.system_calls == [["m1", "bad"]]       # only entries without a NOMAD cell


def test_cached_matid_cells_are_reused_only_with_the_same_method(tmp_path):
    fake = Fake()
    _fetch(tmp_path, fake)
    records, _, stats = _fetch(tmp_path, fake)          # everything from the cache
    assert fake.system_calls == [["m1", "bad"]]
    assert stats["n_matid_computed"] == 0 and stats["cells"]["matid"] == 1

    # cells and failures of an older method (or of the old fallback) are redone
    cache = tmp_path / "entries.jsonl"
    with open(cache, "a") as fh:
        fh.write(json.dumps(dict(records["m1"], matid_method="old")) + "\n")
        fh.write(json.dumps({"entry_id": "bad", "skipped":
                             "no conventional cell, MatID fallback: MatID failed"}) + "\n")
    _, _, stats = _fetch(tmp_path, fake)
    assert fake.system_calls[-1] == ["m1", "bad"]
    assert stats["n_matid_computed"] == 1


def test_mixed_material_keeps_all_entries(tmp_path):
    """Before: entries without a NOMAD cell were dropped when the material had
    any NOMAD cell. Now all are used; the representative tie-break still
    prefers a NOMAD cell."""
    import scipy.sparse as sp

    class Client:
        def __init__(self):
            self.fake = Fake()

        def iter_index(self, query):
            yield from (("n1", "Q"), ("m1", "Q"), ("m2", "Q"))

        def fetch_archives(self, ids):
            return self.fake.fetch(ids)

        def fetch_systems(self, ids):
            return self.fake.fetch_system(ids)

    class Calc:
        species, hash, n_features, mbtr_config = ["Si"], "h", 3, {}

        def __init__(self, species):
            pass

        def describe(self, entry):
            class R:
                row, reason = sp.csr_matrix(np.ones((1, 3), np.float32)), None
            return R()

    from nomad_materials.data_processing.materials_db.timing import PipelineTimer

    timer, warnings = PipelineTimer(), []
    rows, _, report = pipeline.run_pipeline(
        tmp_path, Client(), ["Q"], make_calc=Calc, log=lambda m: None,
        warn=warnings.append, timer=timer)
    assert report["n_entries_used"] == 3 and report["entries_not_used"] == {}
    assert rows[0]["data"]["source_entry_ids"] == ["m1", "m2", "n1"]
    assert timer.counts["cells"]["nomad"] == 1 and timer.counts["cells"]["matid"] == 2
    assert warnings == []
    s = timer.summary_fields()
    assert s["query"]["cells"]["failed"] == 0
    rep = s["representative"]
    assert rep["n_with_nomad_cell"] + rep["n_with_matid_cell"] == 1
