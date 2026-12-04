"""Structure per entry (ACTION_PLAN.md step 4), from results.material.topology:
the "conventional cell" (atoms + symmetry.wyckoff_sets) gives cell, symmetry
and Wyckoff sets; otherwise MatID on the "original" gives all three; never
mixed. Entries selected by label. One archive read per entry, no computation
at fetch time (no network)."""
import json

import numpy as np
import pytest

pytest.importorskip("matid")
pytest.importorskip("nomad")
from ase.build import bulk  # noqa: E402
from nomad_fakes import (  # noqa: E402
    ORIGINAL_REF,
    atoms_dict,
    conventional_topology,
    original_topology,
)

from nomad_materials.data_processing.materials_db import (  # noqa: E402
    material_ids,
    pipeline,
)
from nomad_materials.data_processing.materials_db.nomad_data import (  # noqa: E402
    ARCHIVE_REQUIRED,
    parse_hit,
    resolve_structure,
)

# conventional-cell values MatID would never produce: show where a value came from
CONV_SYMMETRY = {"space_group_number": 227, "space_group_symbol": "Fd-3m",
                 "prototype_name": "diamond", "prototype_label_aflow": "A_cF8_227_a"}
CONV_WYCKOFF = [{"wyckoff_letter": "a", "element": "Si",
                 "indices": [0, 1, 2, 3, 4, 5, 6, 7], "x": 0.125}]
CONV_CASES = ("no conventional cell", "conventional cell without atoms",
              "conventional cell without wyckoff_sets")


def hit(eid, *, conv="complete", original=True, a_conv=5.43, a_orig=5.44,
        mid="Q", material_symmetry=None, order=None):
    """An API-shaped ARCHIVE_REQUIRED hit. ``conv``: 'complete' or one of
    CONV_CASES; ``original``: an "original" entry whose atoms (primitive
    diamond Si, a_orig) sit at the referenced path; ``order``: labels in
    this order instead of original, subsystem, conventional cell."""
    topology = {"subsystem": {"label": "subsystem", "atoms_ref": ORIGINAL_REF}}
    if original:
        topology["original"] = original_topology()
    if conv != "no conventional cell":
        c = conventional_topology(bulk("Si", "diamond", a=a_conv, cubic=True),
                                  symmetry=CONV_SYMMETRY,
                                  wyckoff=(conv != "conventional cell "
                                           "without wyckoff_sets"))
        if "wyckoff_sets" in c["symmetry"]:
            c["symmetry"]["wyckoff_sets"] = [dict(w) for w in CONV_WYCKOFF]
        if conv == "conventional cell without atoms":
            del c["atoms"]
        topology["conventional cell"] = c
    labels = order or ["original", "subsystem", "conventional cell"]
    material = {"material_id": mid, "elements": ["Si"],
                "symmetry": material_symmetry or {"space_group_number": 227,
                                                  "space_group_symbol": "Fd-3m"},
                "topology": [topology[x] for x in labels if x in topology]}
    archive = {"metadata": {"entry_id": eid}, "results": {"material": material}}
    if original:          # where the API puts the resolved atoms_ref
        archive["run"] = [{"system": [
            {"atoms": atoms_dict(bulk("Si", "diamond", a=a_orig))}]}]
    return {"entry_id": eid, "archive": archive}


def resolve(h):
    return resolve_structure(parse_hit(h), material_ids.cell_method())


# --------------------------------------------------------------------------- #
def test_one_request_template():
    assert set(ARCHIVE_REQUIRED) == {"metadata", "results", "run[0]"}
    assert set(ARCHIVE_REQUIRED["results"]) == {"material"}     # no structures
    material = ARCHIVE_REQUIRED["results"]["material"]
    assert material["symmetry"] == "*"
    topo = material["topology"]
    assert topo["symmetry"] == "*"                   # incl. its wyckoff_sets
    assert topo["atoms_ref"] == "*"                  # the reference string only
    assert set(topo["atoms"]) >= {"lattice_vectors", "positions", "labels"}
    # one system only: the last of run[0], with its flag
    assert ARCHIVE_REQUIRED["run[0]"] == {"system[-1]": {
        "is_representative": "*", "atoms": topo["atoms"]}}


def test_complete_conventional_cell_gives_everything_and_ignores_the_original():
    entry, reason = resolve(hit("e"))
    assert reason == ""
    assert entry["structure_source"] == "archive"
    assert entry["conventional_source"] == "nomad"
    # SI -> Angstrom; the conventional cell's 5.43, not the original's 5.44
    np.testing.assert_allclose(entry["cellpar"], [5.43] * 3 + [90] * 3, atol=1e-9)
    assert len(entry["symbols"]) == 8
    assert entry["symmetry"] == CONV_SYMMETRY       # the conventional cell's
    assert entry["wyckoff_sets"] == CONV_WYCKOFF
    assert "matid_method" not in entry
    # also without an original
    entry, _ = resolve(hit("e", original=False))
    assert entry["structure_source"] == "archive"


def test_complete_conventional_cell_is_not_stored_with_the_original():
    fetched = parse_hit(hit("e"))
    assert "original_atoms" not in fetched and "missing" not in fetched
    assert fetched["topology_labels"] == ["original", "subsystem", "conventional cell"]


@pytest.mark.parametrize("conv", CONV_CASES)
def test_incomplete_conventional_cell_takes_everything_from_matid(conv):
    entry, reason = resolve(hit("e", conv=conv))
    assert reason == ""
    assert entry["structure_source"] == "matid"
    assert entry["matid_method"] == material_ids.cell_method()
    # the original's cell (5.44, primitive -> conventional 8 atoms)
    np.testing.assert_allclose(entry["cellpar"], [5.44] * 3 + [90] * 3, atol=1e-6)
    assert len(entry["symbols"]) == 8
    # symmetry and Wyckoff sets from MatID too: no archive value survives
    assert entry["symmetry"]["space_group_number"] == 227
    assert "prototype_name" not in entry["symmetry"]
    assert [w["wyckoff_letter"] for w in entry["wyckoff_sets"]] == ["a"]
    assert "x" not in entry["wyckoff_sets"][0]


@pytest.mark.parametrize("conv", CONV_CASES)
def test_incomplete_conventional_cell_and_no_original_is_a_failure(conv):
    entry, reason = resolve(hit("e", conv=conv, original=False))
    assert entry is None
    assert reason.startswith("no structure: topology lacks ")
    assert reason.endswith(" and has no original structure")


def test_original_atoms_inline_are_used_too():
    h = hit("e", conv="no conventional cell")
    (orig, _) = h["archive"]["results"]["material"]["topology"]
    orig["atoms"] = h["archive"].pop("run")[0]["system"][0]["atoms"]
    del orig["atoms_ref"]
    entry, _ = resolve(h)
    assert entry["structure_source"] == "matid"


def api_shaped(h, flag=True):
    """As the API returns it with run[0].system[-1] in the template: the
    reference unresolved (index 15 not in the hit), the last system with its
    is_representative flag."""
    for t in h["archive"]["results"]["material"]["topology"]:
        if "atoms_ref" in t:
            t["atoms_ref"] = "/run/0/system/15/atoms"
    if "run" in h["archive"]:
        h["archive"]["run"][0]["system"][-1]["is_representative"] = flag
    return h


def test_original_is_the_flagged_last_system_when_the_reference_is_not_in_the_hit():
    h = api_shaped(hit("e", conv="no conventional cell"))
    entry, _ = resolve(h)
    assert entry["structure_source"] == "matid"
    assert entry["matid_input"] == ("topology original (run[0].system[-1], "
                                    "is_representative)")
    np.testing.assert_allclose(entry["cellpar"][:3], [5.44] * 3, atol=1e-6)


def test_original_elsewhere_than_the_last_system_is_a_failure():
    h = api_shaped(hit("e", conv="no conventional cell"), flag=False)
    entry, reason = resolve(h)
    assert entry is None
    assert "the original is not run[0].system[-1]" in reason


# --------------------------------------------------------------------------- #
def no_topology_hit(eid, flag, *, a=5.44, mid="Q"):
    """A NOMAD 1.0.0 entry: no topology; run[0].system[-1] with ``flag``
    (None: the flag is not set)."""
    system = {"atoms": atoms_dict(bulk("Si", "diamond", a=a))}
    if flag is not None:
        system["is_representative"] = flag
    return {"entry_id": eid, "archive": {
        "metadata": {"entry_id": eid},
        "results": {"material": {"material_id": mid, "elements": ["Si"],
                                 "symmetry": {"space_group_number": 227}}},
        "run": [{"system": [system]}]}}


@pytest.mark.parametrize("flag, source", [
    (True, "run[0].system[-1] (is_representative)"),
    (None, "run[0].system[-1] (no flag)")])
def test_no_topology_takes_the_last_system_with_matid(flag, source):
    fetched = parse_hit(no_topology_hit("e", flag))
    assert fetched["topology_labels"] == [] and fetched["matid_input"] == source
    entry, reason = resolve_structure(fetched, material_ids.cell_method())
    assert reason == ""
    assert entry["structure_source"] == "matid" and entry["matid_input"] == source
    np.testing.assert_allclose(entry["cellpar"], [5.44] * 3 + [90] * 3, atol=1e-6)
    assert entry["symmetry"]["space_group_number"] == 227
    assert [w["wyckoff_letter"] for w in entry["wyckoff_sets"]] == ["a"]


def test_no_topology_and_another_system_flagged_is_a_failure():
    entry, reason = resolve(no_topology_hit("e", False))
    assert entry is None
    assert reason == ("no structure: no topology, and run[0].system[-1] is not the "
                      "representative system (another one is flagged; not fetched)")


def test_no_topology_and_no_system_is_a_failure():
    h = no_topology_hit("e", True)
    del h["archive"]["run"]
    entry, reason = resolve(h)
    assert entry is None
    assert reason == "no structure: no topology and no run[0].system[-1].atoms"


def test_unresolved_reference_and_no_last_system_is_a_failure():
    h = hit("e", conv="no conventional cell")
    del h["archive"]["run"]                   # reference not resolvable
    entry, reason = resolve(h)
    assert entry is None and "was not fetched" in reason


def test_labels_are_selected_by_label_and_odd_positions_flagged():
    h = hit("e", order=["conventional cell", "subsystem", "original"])
    fetched = parse_hit(h)
    assert fetched["topology_order_unexpected"] == [
        "'original' at [2]", "'conventional cell' at [0]"]
    entry, _ = resolve(h)
    assert entry["structure_source"] == "archive"
    assert entry["symmetry"] == CONV_SYMMETRY
    assert "topology_order_unexpected" not in parse_hit(hit("e"))


def test_symmetry_disagreement_is_reported_not_resolved():
    h = hit("e", material_symmetry={"space_group_number": 141,
                                    "space_group_symbol": "I4_1/amd"})
    fetched = parse_hit(h)
    assert fetched["symmetry_disagreement"] == {
        "material": [141, "I4_1/amd"], "conventional_cell": [227, "Fd-3m"]}
    entry, _ = resolve(h)
    assert entry["symmetry"]["space_group_number"] == 227   # the conventional cell's
    # a field only one side has is no disagreement
    h = hit("e", material_symmetry={"space_group_number": 227})
    assert "symmetry_disagreement" not in parse_hit(h)


def test_matid_failure_has_a_reason():
    h = hit("e", conv="no conventional cell")
    h["archive"]["run"][0]["system"][0]["atoms"]["periodic"] = [False] * 3
    entry, reason = resolve(h)
    assert entry is None
    assert reason == "MatID: original structure is not periodic in 3D"


# --------------------------------------------------------------------------- #
class Fake:
    """a1, a2: complete conventional cell; m1: no Wyckoff sets -> MatID on
    the original; bad: no conventional cell, no original."""

    def __init__(self):
        self.calls = []

    def fetch(self, ids):
        self.calls.append(list(ids))
        out = []
        for e in ids:
            if e.startswith("a"):
                out.append(hit(e))
            elif e == "bad":
                out.append(hit(e, conv="no conventional cell", original=False,
                               mid="B"))
            else:
                out.append(hit(e, conv="conventional cell without wyckoff_sets"))
        return out


IDS = ["a1", "a2", "m1", "bad"]


def test_fetch_is_one_read_per_entry_and_computes_nothing(tmp_path, monkeypatch):
    def no_matid(*a, **k):
        raise AssertionError("MatID at fetch time")
    monkeypatch.setattr(material_ids, "symmetry_analyzer", no_matid)
    fake = Fake()
    records, missing = pipeline.fetch_entries(
        fake.fetch, IDS, tmp_path / "f.jsonl", log=lambda m: None)
    assert fake.calls == [IDS]                    # one request, nothing else
    assert set(records) == set(IDS) and missing == {}
    assert records["m1"]["missing"] == ["conventional cell wyckoff_sets"]
    assert records["m1"]["original_atoms"]["positions"]
    # cached: nothing is fetched again
    pipeline.fetch_entries(fake.fetch, IDS, tmp_path / "f.jsonl", log=lambda m: None)
    assert fake.calls == [IDS]


def test_fetch_cache_of_another_version_is_fetched_again(tmp_path):
    cache = tmp_path / "f.jsonl"
    cache.write_text(json.dumps({"entry_id": "a1", "fetch_version": 2}) + "\n")
    fake = Fake()
    pipeline.fetch_entries(fake.fetch, ["a1"], cache, log=lambda m: None)
    assert fake.calls == [["a1"]]


def test_fetch_throttle_spaces_the_requests(tmp_path):
    now, sleeps = [0.0], []

    def sleep(s):
        sleeps.append(round(s, 6))
        now[0] += s

    def fetch(ids):                     # each request takes 0.5 s
        now[0] += 0.5
        return Fake().fetch(ids)

    pipeline.fetch_entries(fetch, IDS, tmp_path / "f.jsonl", batch=1,
                           log=lambda m: None, min_interval_s=2.0, sleep=sleep,
                           clock=lambda: now[0])
    assert sleeps == [1.5, 1.5, 1.5]    # 4 requests, 2 s apart


def test_resolve_reuses_matid_results_only_with_the_same_method(tmp_path, monkeypatch):
    fake = Fake()
    fetched, _ = pipeline.fetch_entries(fake.fetch, IDS, tmp_path / "f.jsonl",
                                        log=lambda m: None)
    cache, stats = tmp_path / "s.jsonl", {}
    entries, failed = pipeline.resolve_entries(fetched, IDS, cache,
                                               log=lambda m: None, stats=stats)
    assert {e: r["structure_source"] for e, r in entries.items()} == {
        "a1": "archive", "a2": "archive", "m1": "matid"}
    assert set(failed) == {"bad"}
    assert stats == {"cells": {"nomad": 2, "matid": 1, "failed": 1},
                     "n_matid_computed": 1}
    pipeline.resolve_entries(fetched, IDS, cache, log=lambda m: None, stats=stats)
    assert stats["n_matid_computed"] == 0                  # from the cache
    monkeypatch.setattr(material_ids, "cell_method", lambda: "another method")
    pipeline.resolve_entries(fetched, IDS, cache, log=lambda m: None, stats=stats)
    assert stats["n_matid_computed"] == 1                  # recomputed


# --------------------------------------------------------------------------- #
class Client:
    def __init__(self):
        self.fake = Fake()

    def iter_index(self, query):
        yield from (("a1", "Q"), ("m1", "Q"), ("a2", "Q"), ("bad", "B"))

    def fetch_archives(self, ids):
        return self.fake.fetch(ids)


class Calc:
    species, hash, n_features, mbtr_config = ["Si"], "h", 3, {}

    def __init__(self, species):
        pass

    def describe(self, entry):
        import scipy.sparse as sp

        class R:
            row, reason = sp.csr_matrix(np.ones((1, 3), np.float32)), None
        return R()


def test_pipeline_keeps_mixed_sources_and_lists_failures(tmp_path):
    from nomad_materials.data_processing.materials_db.layout import MaterialsRoot
    from nomad_materials.data_processing.materials_db.timing import PipelineTimer

    timer, warnings = PipelineTimer(), []
    root = MaterialsRoot(tmp_path / "stores")
    report = pipeline.process_materials(
        Client(), ["Q", "B"], root, work=tmp_path / "work", make_calc=Calc,
        log=lambda m: None, warn=warnings.append, timer=timer)
    assert report["n_entries_used"] == 3
    assert timer.counts["cells"]["nomad"] == 2 and timer.counts["cells"]["matid"] == 1
    # the entry without structure and its material are failures, not errors
    assert report["failures"] == [
        {"material_id": "B", "entry_id": "bad", "stage": "structure",
         "reason": "no structure: topology lacks conventional cell and has no "
                   "original structure"},
        {"material_id": "B", "entry_id": None, "stage": "material",
         "reason": "no usable entries"}]
    assert report["no_usable_entries"] == ["B"]
    assert report["symmetry_disagreements"] == []
    assert len(warnings) == 1 and "1 of 4 sampled entries not used" in warnings[0]
    # the record keeps the representative's source, symmetry and Wyckoff sets
    s = root.records.get_many(["Q"])["Q"]["structure"]
    assert s["structure_source"] == "archive"         # tie-break prefers archive
    assert s["symmetry"] == CONV_SYMMETRY and s["wyckoff_sets"] == CONV_WYCKOFF


def test_pipeline_reports_disagreements_and_odd_label_positions(tmp_path):
    from nomad_materials.data_processing.materials_db.layout import MaterialsRoot

    class Odd(Client):
        def fetch_archives(self, ids):
            return [hit(e, order=["subsystem", "original", "conventional cell"],
                        material_symmetry={"space_group_number": 141})
                    for e in ids]

    warnings = []
    report = pipeline.process_materials(
        Odd(), ["Q"], MaterialsRoot(tmp_path / "s"), work=tmp_path / "w",
        make_calc=Calc, log=lambda m: None, warn=warnings.append)
    assert [d["entry_id"] for d in report["symmetry_disagreements"]] == [
        "a1", "a2", "m1"]
    assert report["topology_order_unexpected"]["a1"] == ["'original' at [1]"]
    assert any("topology labels elsewhere" in w for w in warnings)
    assert any("differs from the conventional cell" in w for w in warnings)


def test_fetch_and_compute_can_run_apart(tmp_path):
    """compute_materials needs only fetch_materials' JSON result and the work
    directory: the action stores the one and keeps the other between
    activities."""
    from nomad_materials.data_processing.materials_db.layout import MaterialsRoot

    root = MaterialsRoot(tmp_path / "stores")
    work = tmp_path / "work"
    fetched = pipeline.fetch_materials(Client(), ["Q", "B"], root, work=work,
                                       log=lambda m: None)
    fetched = json.loads(json.dumps(fetched))          # stored and read back
    report = pipeline.compute_materials(fetched, root, work=work, make_calc=Calc,
                                        log=lambda m: None)
    assert report["n_materials"] == 1 and report["with_mbtr"] == ["Q"]
