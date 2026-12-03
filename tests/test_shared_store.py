"""Nearest neighbours across *.materials.json files: two files processed one
after the other with a shared cache_dir (feature store + materials registry).
Fake NOMAD client and fake MBTR (no network, no dscribe).

Four diamond-Si materials; the fake MBTR is a Gaussian bump at the lattice
constant, so similarity falls off with |a1 - a2|:
  file 1: A1 (a = 5.40), A2 (a = 5.80)
  file 2: B1 (a = 5.42), B2 (a = 5.78)
With k = 1, B1's nearest neighbour is A1 and B2's is A2 -- but only if the
kNN of file 2 sees the materials of file 1.
"""
import json

import numpy as np
import pytest

pytest.importorskip("matid")
pytest.importorskip("nomad")
from ase.build import bulk  # noqa: E402
from nomad.datamodel import EntryArchive, EntryMetadata  # noqa: E402
from nomad_fakes import FakeCalc  # noqa: E402

from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402
from nomad_materials.data_processing.materials_db.ego_graph import (  # noqa: E402
    FIGURE_LABEL,
    LEGEND,
)

LATTICE = {"A1": 5.40, "A2": 5.80, "B1": 5.42, "B2": 5.78}
FILE_1, FILE_2 = ["A1", "A2"], ["B1", "B2"]

def conventional_hit(eid, mid):
    at = bulk("Si", "diamond", a=LATTICE[mid], cubic=True)
    return {"entry_id": eid, "archive": {"metadata": {"entry_id": eid}, "results": {
        "material": {"material_id": mid, "elements": ["Si"]},
        "properties": {"structures": {"structure_conventional": {
            "lattice_vectors": (np.asarray(at.cell) * 1e-10).tolist(),
            "cartesian_site_positions": (at.positions * 1e-10).tolist(),
            "species_at_sites": at.get_chemical_symbols()}}}}}}


class FakeClient:
    """Two entries per material; serves only the materials queried."""
    n_requests = 0

    def iter_index(self, query):
        for mid in query["results.material.material_id"]["any"]:
            yield f"{mid}-e1", mid
            yield f"{mid}-e2", mid

    def fetch_archives(self, ids):
        return [conventional_hit(e, e.split("-")[0]) for e in ids]


class Logger:
    def __init__(self):
        self.events = []

    def __getattr__(self, level):
        return lambda event, **kw: self.events.append((level, event, kw))


@pytest.fixture(autouse=True)
def _no_dscribe(monkeypatch):
    # the store records the dscribe version; not installed everywhere
    monkeypatch.setattr(M, "dscribe_version", lambda: "test")


def process(tmp_path, name, mids, cache_dir, extra=None):
    from nomad_materials.parsers import MaterialsParserEntryPoint

    path = tmp_path / f"{name}.materials.json"
    path.write_text(json.dumps({"material_ids": mids, **(extra or {})}))
    parser = MaterialsParserEntryPoint(
        name="MaterialsParser", k=1,
        cache_dir=str(cache_dir) if cache_dir else None).load()
    parser.client = lambda cfg: FakeClient()
    parser.make_calc = FakeCalc
    children = {}
    for m in mids:
        children[m] = EntryArchive(metadata=EntryMetadata(entry_id=f"ME-{m}"))
    log = Logger()
    parser.parse(str(path), EntryArchive(), logger=log, child_archives=children)
    return children, log


def nearest(child):
    return [n.material_id for n in sorted(child.data.nearest_neighbors,
                                          key=lambda n: n.rank)]


def figure(child):
    (fig,) = [f.figure for f in child.data.figures if f.label == FIGURE_LABEL]
    return fig


def warnings(log):
    return [e for level, e, _ in log.events if level == "warning"]


def test_second_file_finds_neighbours_from_the_first(tmp_path):
    cache = tmp_path / "cache"
    first, _ = process(tmp_path, "one", FILE_1, cache)
    assert nearest(first["A1"]) == ["A2"]           # only file 1 in the store yet
    second, log = process(tmp_path, "two", FILE_2, cache)
    assert nearest(second["B1"]) == ["A1"]
    assert nearest(second["B2"]) == ["A2"]
    # neighbour entry ids are the representatives of file 1's materials
    nb = sorted(second["B1"].data.nearest_neighbors, key=lambda n: n.rank)[0]
    assert nb.entry_id == first["A1"].data.representative_entry_id
    assert nb.same_element_set is True
    report = next(kw["data"] for _, e, kw in log.events
                  if e == "materials pipeline done")
    assert report["n_materials_in_store"] == 4
    assert not warnings(log)


def test_figure_shows_neighbours_from_other_files_with_details(tmp_path):
    cache = tmp_path / "cache"
    process(tmp_path, "one", FILE_1, cache)
    second, _ = process(tmp_path, "two", FILE_2, cache,
                        extra={"ego_graph_two_hops": True})
    fig = figure(second["B1"])
    traces = {t["name"]: t for t in fig["data"] if t.get("name")}
    assert LEGEND["unknown"] not in traces           # every node has details
    labels = " ".join(t for v in traces.values() for t in v["text"])
    hover = " ".join(t for v in traces.values() for t in v["hovertext"])
    # A1 (file 1): formula from the registry and a link to its materials entry
    assert "ME-A1" in labels and "<a href=" in labels
    assert "material_id: A1" in hover and "Si8" in hover
    # 2 hops: A1's own neighbour (A2, from file 1's registry record) is drawn
    assert "material_id: A2" in hover


def test_stores_hold_every_material_of_both_files(tmp_path):
    from nomad_materials.data_processing.materials_db.layout import MaterialsRoot

    cache = tmp_path / "cache"
    process(tmp_path, "one", FILE_1, cache)
    process(tmp_path, "two", FILE_2, cache)
    root = MaterialsRoot(cache)
    records = root.records.latest()
    assert sorted(records) == ["A1", "A2", "B1", "B2"]
    assert records["A1"]["formula"] == "Si8"
    assert records["A1"]["symmetry"]["space_group_number"] == 227
    locations = root.entries.latest()
    assert locations["A1"]["entry_id"] == "ME-A1"
    neighbours = root.neighbours(FakeCalc.hash).latest()
    assert [n[0] for n in neighbours["B1"]["neighbours"]] == ["A1"]
    # A1 was processed before B1 existed: its list is not updated (documented)
    assert [n[0] for n in neighbours["A1"]["neighbours"]] == ["A2"]
    # no file per material anywhere
    assert len(list((cache / "records" / "shards").glob("*.jsonl"))) == 2


def test_without_cache_dir_neighbours_stay_within_the_file(tmp_path):
    process(tmp_path, "one", FILE_1, None)
    second, log = process(tmp_path, "two", FILE_2, None)
    assert nearest(second["B1"]) == ["B2"]
    assert any("cache_dir is not set" in w for w in warnings(log))


def test_species_in_the_config_file_is_ignored(tmp_path):
    cache = tmp_path / "cache"
    _, log = process(tmp_path, "one", FILE_1, cache, extra={"species": "observed"})
    assert any("'species' in the config file is ignored" in w for w in warnings(log))
    (store,) = cache.glob("mbtr-*")
    assert len(json.loads((store / "store.json").read_text())["species"]) == 118
