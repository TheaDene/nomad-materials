"""Nearest-neighbour ego graph (PlotlyFigure) of entries built by the
parser's pipeline (process_materials -> compute_neighbours -> build_entries):
10 diamond-Si materials with graded lattice constants, entries for 7 of them,
so several neighbours lie outside the built set. No network, no dscribe
(nomad_fakes.FakeCalc)."""
import json
import math

import numpy as np
import pytest

pytest.importorskip("matid")
pytest.importorskip("nomad")
from ase.build import bulk  # noqa: E402
from nomad.datamodel import EntryArchive, EntryMetadata  # noqa: E402
from nomad_fakes import FakeCalc  # noqa: E402

from nomad_materials.data_processing.materials_db.ego_graph import (  # noqa: E402
    COLOURS,
    FIGURE_LABEL,
    LEGEND,
    MIN_RADIUS_FRACTION,
    Node,
    add_ego_graphs,
    ego_graph_figure,
)

K = 5
# material_id -> lattice constant (Angstrom); FakeCalc's similarity falls off
# with the difference, so the neighbour lists are graded and deterministic
LATTICE = {f"M{i}": round(5.40 + 0.03 * i, 2) for i in range(10)}
BUILT = sorted(LATTICE)[:7]           # M7..M9: neighbours outside the set
CENTRE = "M6"                         # edge of the set: has outside neighbours


def _hit(eid, mid):
    at = bulk("Si", "diamond", a=LATTICE[mid], cubic=True)
    return {"entry_id": eid, "archive": {"metadata": {"entry_id": eid}, "results": {
        "material": {"material_id": mid, "elements": ["Si"]},
        "properties": {"structures": {"structure_conventional": {
            "lattice_vectors": (np.asarray(at.cell) * 1e-10).tolist(),
            "cartesian_site_positions": (at.positions * 1e-10).tolist(),
            "species_at_sites": at.get_chemical_symbols()}}}}}}


class _Client:
    n_requests = 0

    def iter_index(self, query):
        for mid in query["results.material.material_id"]["any"]:
            for i in range(2):
                yield f"{mid}-e{i}", mid

    def fetch_archives(self, ids):
        return [_hit(e, e.split("-")[0]) for e in ids]


@pytest.fixture(scope="module")
def children(tmp_path_factory):
    from nomad_materials.data_processing.materials_db import mbtr as M
    from nomad_materials.data_processing.materials_db import pipeline as P
    from nomad_materials.data_processing.materials_db.entries import build_entries
    from nomad_materials.data_processing.materials_db.layout import (
        MaterialsRoot,
        MaterialsSettings,
    )
    from nomad_materials.data_processing.materials_db.neighbours import (
        compute_neighbours,
    )

    root = MaterialsRoot(tmp_path_factory.mktemp("materials"))
    settings = MaterialsSettings(k=K)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(M, "dscribe_version", lambda: "test")
        P.process_materials(_Client(), list(LATTICE), root, settings,
                            make_calc=FakeCalc, log=lambda m: None)
        compute_neighbours(root, settings, make_calc=FakeCalc, log=lambda m: None)
        kids = {m: EntryArchive(metadata=EntryMetadata(entry_id=f"ME-{m}"))
                for m in BUILT}
        out = build_entries(root, settings, kids, make_calc=FakeCalc)
    assert out["built"] == BUILT
    for kid in kids.values():
        kid.data.figures = []         # each test draws its own figures
    return kids


def nodes_of(fig):
    """material traces only (legend name set): name -> trace"""
    return {t["name"]: t for t in fig["data"] if t.get("name")}


def n_nodes(fig):
    return sum(len(t["x"]) for t in nodes_of(fig).values())


def edges_of(fig):
    return [t for t in fig["data"] if t["mode"] == "lines"]


def neighbours(child, k=K):
    rows = sorted(child.data.nearest_neighbors, key=lambda n: n.rank)
    return [n for n in rows if n.descriptor == child.data.knn_descriptor][:k]


def test_one_figure_per_entry_one_hop(children):
    ids = {m: f"E-{m[:6]}" for m in children}
    assert add_ego_graphs(children, k=K, url_of=lambda e: f"/gui/entry/id/{e}",
                          entry_ids=ids) == len(children)
    inset = set(children)
    for mid, child in children.items():
        figs = [f for f in child.data.figures if f.label == FIGURE_LABEL]
        assert len(figs) == 1
        fig = figs[0].figure
        nb = neighbours(child)
        assert n_nodes(fig) == 1 + len(nb)                 # centre + k neighbours
        assert len(edges_of(fig)) == len(nb)               # one edge per neighbour
        tr = nodes_of(fig)
        assert len(tr["This material"]["x"]) == 1
        assert (tr["This material"]["x"], tr["This material"]["y"]) == ([0.0], [0.0])
        assert tr["This material"]["marker"]["color"] == COLOURS["centre"]
        # all materials are Si: every neighbour in the set has the same
        # element set; outside the set the stored same_element_set flag decides
        n_same = sum(1 for n in nb if (n.material_id in inset) or n.same_element_set)
        assert len(tr.get("Same element set", {"x": []})["x"]) == n_same
        assert len(tr.get("Different element set", {"x": []})["x"]) == len(nb) - n_same
        # links only to entries of this set; hover carries the material_id
        labels = " ".join(t for name, v in tr.items() if name != "This material"
                          for t in v["text"])
        assert labels.count("<a href=") == sum(1 for n in nb if n.material_id in inset)
        # the centre has no label (the title names it; it is this entry)
        assert tr["This material"]["text"] == [""]
        hover = " ".join(t for v in tr.values() for t in v["hovertext"])
        for n in nb:
            assert n.material_id in hover and f"{n.similarity:.4f}" in hover


def test_radial_distance_is_one_minus_similarity(children):
    mid = CENTRE
    nb = neighbours(children[mid])
    nodes = {m: _node(c) for m, c in children.items()}
    fig = ego_graph_figure(mid, nodes, k=K)
    rmax = max(1 - n.similarity for n in nb)
    ends = {}
    for e in edges_of(fig):
        ends[(e["x"][1], e["y"][1])] = e
    radii = sorted(round(math.hypot(x, y), 3) for x, y in ends)
    expect = sorted(round(max(1 - n.similarity, MIN_RADIUS_FRACTION * rmax), 3)
                    for n in nb)
    assert radii == pytest.approx(expect, abs=2e-3)
    # edges are thin and uniform (the distance carries the similarity)
    assert {e["line"]["width"] for e in edges_of(fig)} == {1.5}
    # reference rings at round similarities inside the first-hop radius,
    # each labelled with its similarity
    rings = [sh for sh in fig["layout"]["shapes"] if sh["type"] == "circle"]
    assert 1 <= len(rings) <= 3
    for sh in rings:
        assert 0 < sh["x1"] <= rmax * 1.02 + 1e-4
    labels = {a["text"] for a in fig["layout"]["annotations"]}
    assert all(f"{1 - sh['x1']:g}" in labels or f"{round(1 - sh['x1'], 4):g}" in labels
               for sh in rings)


def _node(child):
    from nomad_materials.data_processing.materials_db.ego_graph import node_from_entry
    return node_from_entry(child.data)


def test_two_hops_nodes_edges_and_determinism(children):
    mid = CENTRE
    nodes = {m: _node(c) for m, c in children.items()}
    fig = ego_graph_figure(mid, nodes, k=K, two_hops=True)
    hop1 = [m for m, _, _ in nodes[mid].neighbours[:K]]
    expect = {mid, *hop1}
    pairs = {frozenset((mid, m)) for m in hop1}
    for p in hop1:
        if p in nodes:
            kids = [m for m, _, _ in nodes[p].neighbours if m != p][:K]
            expect.update(kids)
            pairs.update(frozenset((p, m)) for m in kids if m != mid)
    assert n_nodes(fig) == len(expect)
    assert len(edges_of(fig)) == len(pairs)               # no duplicate edges
    assert n_nodes(fig) > 1 + K                            # really 2 hops here
    # same input -> identical figure (no random layout)
    again = ego_graph_figure(mid, nodes, k=K, two_hops=True)
    assert json.dumps(fig, sort_keys=True) == json.dumps(again, sort_keys=True)
    # and small: no data beyond what is shown
    assert len(json.dumps(fig)) < 20_000


def test_colours_by_element_set():
    nodes = {
        "c": Node("c", "Ga4As4", "F-43m", 216, 10, ("As", "Ga"),
                  neighbours=[("same", 0.9, None), ("diff", 0.8, None),
                              ("out", 0.7, None)]),
        "same": Node("same", "GaAs", "P6_3mc", 186, 5, ("As", "Ga")),
        "diff": Node("diff", "Ga2", "Cmce", 64, 3, ("Ga",)),
    }
    tr = nodes_of(ego_graph_figure("c", nodes))
    assert tr["Same element set"]["marker"]["color"] == COLOURS["same"]
    assert len(tr["Same element set"]["x"]) == 1
    assert len(tr["Different element set"]["x"]) == 1
    assert len(tr[LEGEND["unknown"]]["x"]) == 1
    # marker size grows with n_entries
    assert tr["This material"]["marker"]["size"][0] > tr["Different element set"][
        "marker"]["size"][0]
    # no links without entry ids
    assert not any("<a " in t for v in tr.values() for t in v["text"])


def test_schema_keeps_the_figure_through_normalize(children):
    from nomad.datamodel.metainfo.plot import PlotSection

    from nomad_materials.schema_packages.materials_schema import MaterialsEntry

    assert PlotSection.m_def in MaterialsEntry.m_def.all_base_sections
    mid = sorted(children)[0]
    child = children[mid]
    add_ego_graphs({mid: child}, k=K)
    child.data.normalize(child, logger=_NullLogger())
    assert [f.label for f in child.data.figures] == [FIGURE_LABEL]
    # serialises (the figure is stored as JSON in the archive)
    d = child.m_to_dict()
    assert d["data"]["figures"][0]["figure"]["data"]


class _NullLogger:
    def __getattr__(self, name):
        return lambda *a, **kw: None
