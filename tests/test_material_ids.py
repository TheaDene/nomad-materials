"""Grouping by the queried material_id, the material-id check (archive vs
index), and NOMAD's bulk material_id reproduced with the MatID chain."""

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("matid")
pytest.importorskip("nomad")
from ase.build import bulk  # noqa: E402
from nomad_fakes import si_diamond_results  # noqa: E402

from nomad_materials.data_processing.materials_db import pipeline  # noqa: E402
from nomad_materials.data_processing.materials_db.material_ids import (  # noqa: E402
    atoms_from_archive_system,
    bulk_material_id,
)

SI_DIAMOND_ID = "fh3UBjhUVm4nxzeRd2JJuqw5oXYa"     # NOMAD's material_id of Si (Fd-3m)


def system_dict(atoms, representative=True):
    return {"is_representative": representative, "atoms": {
        "labels": atoms.get_chemical_symbols(),
        "positions": (atoms.positions * 1e-10).tolist(),
        "lattice_vectors": (np.asarray(atoms.cell) * 1e-10).tolist(),
        "periodic": [True, True, True]}}


def test_bulk_material_id_reproduces_nomad():
    assert bulk_material_id(bulk("Si", "diamond", a=5.43)) == SI_DIAMOND_ID
    a = atoms_from_archive_system(system_dict(bulk("Si", "diamond", a=5.43))["atoms"])
    assert bulk_material_id(a) == SI_DIAMOND_ID


# --------------------------------------------------------------------------- #
def conventional_hit(eid, archive_mid, a=5.43):
    at = bulk("Si", "diamond", a=a, cubic=True)
    results = si_diamond_results(at, archive_mid)
    return {"entry_id": eid, "archive": {"metadata": {"entry_id": eid},
                                         "results": results}}


class FakeClient:
    """Index: 3 entries of material Q. Archive: e1 says Q, e2 says OTHER,
    e3 has no material_id."""

    def __init__(self):
        self.archive = {"e1": conventional_hit("e1", "Q"),
                        "e2": conventional_hit("e2", "OTHER", 5.44),
                        "e3": conventional_hit("e3", None, 5.45)}

    def iter_index(self, query):
        yield from (("e1", "Q"), ("e2", "Q"), ("e3", "Q"))

    def fetch_archives(self, ids):
        return [self.archive[e] for e in ids]


class FakeCalc:
    species, hash, n_features, mbtr_config = ["Si"], "h", 3, {}

    def __init__(self, species):
        pass

    def describe(self, entry):
        class R:
            row, reason = sp.csr_matrix(np.ones((1, 3), np.float32)), None
        return R()


def test_entries_are_grouped_by_the_queried_material_id(tmp_path):
    from nomad_materials.data_processing.materials_db.timing import PipelineTimer

    timer, logs = PipelineTimer(), []
    rows, _, report = pipeline.run_pipeline(
        tmp_path, FakeClient(), ["Q"], max_per_material=10, make_calc=FakeCalc,
        log=logs.append, timer=timer)
    assert [r["kvp"]["material_id"] for r in rows] == ["Q"]
    assert rows[0]["data"]["source_entry_ids"] == ["e1", "e2", "e3"]
    c = timer.counts["material_ids"]
    assert (c["n_archive_agree"], c["n_archive_disagree"], c["n_archive_id_missing"]
            ) == (1, 1, 1)
    assert not any(k.startswith("n_computed") for k in c)   # nothing recomputed
    assert any("archive material_id OTHER" in m for m in logs)
    assert not (tmp_path / "material_ids.jsonl").exists()
