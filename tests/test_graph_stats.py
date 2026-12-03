"""Graph statistics of the kNN lists (graph_stats.py): in-degree, mutual
neighbours, uniqueness; only from a full run; reused by the parser; shown
in the entries."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("nomad")
from nomad.datamodel import EntryArchive, EntryMetadata  # noqa: E402
from nomad_fakes import FakeCalc  # noqa: E402
from test_shared_store import FakeClient, Logger  # noqa: E402

from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402
from nomad_materials.data_processing.materials_db.graph_stats import (  # noqa: E402
    GraphStatsError,
    compute_graph_stats,
    full_run,
    graph_stats,
)
from nomad_materials.data_processing.materials_db.layout import (  # noqa: E402
    MaterialsRoot,
    MaterialsSettings,
)


@pytest.fixture(autouse=True)
def _no_dscribe(monkeypatch):
    monkeypatch.setattr(M, "dscribe_version", lambda: "test")


def test_in_degree_mutual_and_categories():
    # a <-> b mutual; c -> a; d -> a; nobody lists c or d
    lists = {"a": ["b"], "b": ["a"], "c": ["a"], "d": ["a"]}
    stats, summary = graph_stats(lists, percentile=95)
    assert {m: s["in_degree"] for m, s in stats.items()} == {
        "a": 3, "b": 1, "c": 0, "d": 0}
    assert {m for m, s in stats.items() if s["has_mutual"]} == {"a", "b"}
    assert {m: s["uniqueness"] for m, s in stats.items()} == {
        "a": "representative", "b": "typical", "c": "unique", "d": "unique"}
    assert summary["n_unique"] == 2 and summary["n_representative"] == 1


def test_ties_at_the_threshold_are_representative():
    # in-degrees 1, 1, 1, 0: the 95th percentile is 1, so all three are in
    lists = {"a": ["b"], "b": ["c"], "c": ["a"], "d": []}
    stats, summary = graph_stats(lists, percentile=95)
    assert summary["representative_threshold"] == 1
    assert [m for m, s in stats.items() if s["uniqueness"] == "representative"] == [
        "a", "b", "c"]


def test_self_and_duplicate_ids_do_not_count():
    stats, _ = graph_stats({"a": ["a", "b", "b"], "b": []})
    assert stats["b"]["in_degree"] == 1 and stats["a"]["in_degree"] == 0
    assert not stats["a"]["has_mutual"]


def _process(tmp_path, name, mids, cache, k=1):
    """One *.materials.json through the parser (fake client and MBTR)."""
    from nomad_materials.parsers import MaterialsParserEntryPoint

    path = tmp_path / f"{name}.materials.json"
    path.write_text(json.dumps({"material_ids": mids}))
    parser = MaterialsParserEntryPoint(name="MaterialsParser", k=k,
                                       cache_dir=str(cache)).load()
    parser.client = lambda cfg: FakeClient()
    parser.make_calc = FakeCalc
    children = {m: EntryArchive(metadata=EntryMetadata(entry_id=f"ME-{m}"))
                for m in mids}
    log = Logger()
    parser.parse(str(path), EntryArchive(), logger=log, child_archives=children)
    return children, log


def test_per_upload_lists_are_not_a_full_run(tmp_path):
    cache = tmp_path / "cache"
    _process(tmp_path, "one", ["A1", "A2"], cache)
    _process(tmp_path, "two", ["B1", "B2"], cache)
    # file one's lists were built before file two existed: another build
    with pytest.raises(GraphStatsError, match="not a full run"):
        compute_graph_stats(cache, MaterialsSettings(k=1), make_calc=FakeCalc)


def test_full_run_then_reprocessing_keeps_its_lists_and_shows_the_stats(tmp_path):
    cache = tmp_path / "cache"
    _process(tmp_path, "one", ["A1", "A2"], cache)
    _process(tmp_path, "two", ["B1", "B2"], cache)
    settings = MaterialsSettings(k=1)
    run = full_run(cache, settings, make_calc=FakeCalc, log=lambda *_: None)
    assert run["graph_stats"]["n_materials"] == 4
    # LATTICE: A1 5.40 ~ B1 5.42, A2 5.80 ~ B2 5.78 -> two mutual pairs
    again, log = _process(tmp_path, "one", ["A1", "A2"], cache)
    data = again["A1"].data
    assert data.knn_in_degree == 1 and data.knn_has_mutual is True
    assert data.knn_uniqueness in ("typical", "representative")
    # the lists of the full run were kept: same build as the statistics
    assert data.knn_built == data.knn_graph_built == run["graph_stats"]["built"]
    assert any("kept from the full run" in e for _, e, _ in log.events)


def test_entries_without_a_full_run_have_no_stats(tmp_path):
    children, _ = _process(tmp_path, "one", ["A1", "A2"], tmp_path / "cache")
    data = children["A1"].data
    assert data.knn_in_degree is None and data.knn_uniqueness is None
    assert data.knn_graph_built is None


def test_a_k_in_the_config_file_is_ignored(tmp_path):
    from nomad_materials.parsers import MaterialsParserEntryPoint

    parser = MaterialsParserEntryPoint(name="MaterialsParser").load()
    assert parser.settings({"k": 3}).k == parser.k == 10
    root = MaterialsRoot(tmp_path / "r")
    assert root.graph_stats_meta("x") == {}
