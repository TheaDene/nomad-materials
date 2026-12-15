"""'Position in the database' (percentile, global histogram, staleness) and
the similarity-vs-rank panel of the ego graph."""
from __future__ import annotations

import pytest

pytest.importorskip("nomad")
from nomad_materials.data_processing.materials_db.ego_graph import (  # noqa: E402
    COLOURS,
    Node,
    ego_graph_figure,
)
from nomad_materials.data_processing.materials_db.graph_stats import (  # noqa: E402
    SIMILARITY_BINS,
    mean_similarity_position,
    similarity_histogram,
    similarity_percentiles,
)
from nomad_materials.data_processing.materials_db.layout import KNN_K  # noqa: E402
from nomad_materials.data_processing.materials_db.position_figure import (  # noqa: E402
    STALE_TEXT,
    position_figure,
    position_sentence,
    tiles,
)


# --------------------------------------------------------------------------- #
# percentile
# --------------------------------------------------------------------------- #
def test_percentile_counts_strictly_lower_others():
    p = similarity_percentiles({"a": 0.1, "b": 0.5, "c": 0.9})
    assert p == {"a": 0.0, "b": 50.0, "c": 100.0}


def test_ties_share_one_percentile():
    p = similarity_percentiles({"a": 0.2, "b": 0.7, "c": 0.7, "d": 0.9, "e": 0.1})
    assert p["b"] == p["c"] == 50.0             # 2 of the 4 others are lower
    assert p["d"] == 100.0 and p["e"] == 0.0


def test_all_equal_values_are_all_zero():
    assert set(similarity_percentiles(dict.fromkeys("abc", 0.5)).values()) == {0.0}


def test_one_or_two_materials():
    assert similarity_percentiles({"a": 0.3}) == {"a": None}
    assert similarity_percentiles({"a": 0.3, "b": 0.4}) == {"a": 0.0, "b": 100.0}
    assert similarity_percentiles({}) == {}


def test_sentence_rounds_to_whole_numbers():
    assert position_sentence(66.6667) == (
        "Its neighbourhood is more similar than 67 % of materials.")
    assert position_sentence(None) is None


def test_mean_position_and_histogram():
    sims = {"a": [0.9, 0.7], "b": [0.5, 0.5], "c": [], "d": [1.0, 0.98]}
    pos, hist = mean_similarity_position(sims)
    assert set(pos) == {"a", "b", "d"}                   # c has no neighbours
    assert pos["a"]["mean_similarity"] == pytest.approx(0.8)
    assert pos["a"]["mean_similarity_percentile"] == 50.0
    assert len(hist["edges"]) == SIMILARITY_BINS + 1
    assert sum(hist["counts"]) == 3
    assert hist["edges"][0] == pytest.approx(0.5)
    assert hist["edges"][-1] == pytest.approx(0.99)


def test_histogram_of_one_value_is_a_narrow_bin_around_it():
    hist = similarity_histogram([0.7])
    assert sum(hist["counts"]) == 1 and hist["edges"][0] < 0.7 < hist["edges"][-1]


# --------------------------------------------------------------------------- #
# the figure and its staleness
# --------------------------------------------------------------------------- #
def entry(**kw):
    from nomad_materials.schema_packages.materials_schema import (
        MaterialsEntry,
        Neighbourhood,
        NeighbourhoodGraph,
    )

    values = dict(built="B1", list_built="B1", mean_similarity=0.81,
                  mean_similarity_percentile=72.4, uniqueness="typical",
                  in_degree=7, has_mutual=True)
    values.update(kw)
    hood = Neighbourhood(**{k: values[k] for k in ("built", "mean_similarity")})
    graph = NeighbourhoodGraph(**{k: v for k, v in values.items()
                                  if k not in ("built", "mean_similarity")})
    return MaterialsEntry(neighbourhood=hood, neighbourhood_graph=graph)


HIST = similarity_histogram([0.2, 0.5, 0.81, 0.9, 0.95])


def texts(fig):
    return " ".join(a["text"] for a in fig["layout"]["annotations"])


def test_current_statistics_show_histogram_line_sentence_and_facts():
    fig = position_figure(entry(), HIST)
    (bars,) = [t for t in fig["data"] if t["type"] == "bar"]
    assert sum(bars["y"]) == 5 and len(bars["x"]) == SIMILARITY_BINS
    line = fig["layout"]["shapes"][0]
    assert line["type"] == "line" and line["x0"] == line["x1"] == 0.81
    text = texts(fig)
    assert "Its neighbourhood is more similar than 72 % of materials." in text
    assert tiles(entry()) == [
        (f"Mean Similarity to the {KNN_K} Nearest", "0.810", "More similar than 72 %"),
        ("Listed as a Neighbour by", "7", "Materials"),
        ("Uniqueness", "Typical", "Sometimes listed:<br>ordinary neighbourhood")]
    # this material's bin is highlighted
    assert bars["marker"]["color"].count("#3987e5") == 1
    assert f"Mean Similarity to the {KNN_K} Nearest" in fig["layout"]["xaxis"][
        "title"]["text"]


@pytest.mark.parametrize("kw", [
    {"built": "B2"},                         # list rebuilt after the full run
    {"list_built": None},                   # no full run yet
    {"mean_similarity": None},
])
def test_stale_or_missing_statistics_show_only_the_note(kw):
    fig = position_figure(entry(**kw), HIST)
    assert fig["data"] == [] and texts(fig) == STALE_TEXT


def test_no_histogram_is_shown_as_pending():
    assert texts(position_figure(entry(), None)) == STALE_TEXT


def test_singular_neighbour_count_and_no_mutual_tile():
    t = tiles(entry(in_degree=1, has_mutual=False))
    assert t[1] == ("Listed as a Neighbour by", "1", "Material")
    assert "Has Mutually Similar Materials" not in texts(position_figure(entry(), HIST))


@pytest.mark.parametrize("current", [True, False])
def test_every_figure_sets_all_axes(current):
    # the GUI keeps layout keys of the previously shown figure: both
    # figures must say whether each axis is visible
    fig = position_figure(entry(built="B1" if current else "B2"), HIST)
    ego = ego_graph_figure("c", nodes(), k=KNN_K)
    for f in (fig, ego):
        for axis in ("xaxis", "yaxis", "xaxis2", "yaxis2"):
            assert "visible" in f["layout"][axis], axis
    assert fig["layout"]["xaxis"]["visible"] is current


# --------------------------------------------------------------------------- #
# similarity-vs-rank panel
# --------------------------------------------------------------------------- #
def nodes():
    nb = [(f"n{i}", 0.99 - 0.004 * i, None) for i in range(12)]
    out = {"c": Node("c", "Si8", "Fd-3m", 227, 100, ("Si",), neighbours=nb)}
    for i in range(12):
        el = ("Si",) if i % 2 == 0 else ("Ge", "Si")
        out[f"n{i}"] = Node(f"n{i}", "Si2", "P1", 1, 3, el,
                            neighbours=[("c", 0.9, None), (f"x{i}", 0.8, None)])
    return out


def curve_of(fig):
    (curve,) = [t for t in fig["data"] if t.get("xaxis") == "x2"]
    return curve


@pytest.mark.parametrize("two_hops", [False, True])
def test_curve_is_built_from_the_nearest_neighbour_rows(two_hops):
    ns = nodes()
    fig = ego_graph_figure("c", ns, k=KNN_K, two_hops=two_hops)
    curve = curve_of(fig)
    expected = ns["c"].neighbours[:KNN_K]
    assert curve["x"] == list(range(1, KNN_K + 1))       # direct neighbours only
    assert curve["y"] == pytest.approx([s for _, s, _ in expected], abs=1e-4)
    # colours as the nodes: same / different element set
    assert curve["marker"]["color"] == [
        COLOURS["same"] if i % 2 == 0 else COLOURS["different"]
        for i in range(KNN_K)]
    # the hover names the rank and the material
    assert curve["hovertext"][0].startswith("rank 1<br>") and "n0" in curve[
        "hovertext"][0]


def test_curve_axis_shows_the_data_range_not_zero_to_one():
    fig = ego_graph_figure("c", nodes(), k=KNN_K)
    lo, hi = fig["layout"]["yaxis2"]["range"]
    sims = curve_of(fig)["y"]
    assert lo < min(sims) and hi > max(sims)
    assert lo > 0.9 and hi < 1.0                         # 0.954..0.99, padded
    assert fig["layout"]["xaxis2"]["title"]["text"] == f"rank among the {KNN_K} nearest"


def test_graph_labels_carry_the_rank():
    fig = ego_graph_figure("c", nodes(), k=KNN_K)
    labels = [t for tr in fig["data"] if tr.get("name") for t in tr["text"] if t]
    assert sorted(int(t.split(" · ")[0]) for t in labels) == list(range(1, KNN_K + 1))
