"""Representative selection paths: single / medoid / dbscan (representative.py)."""
import numpy as np
import pytest

from nomad_materials.data_processing.materials_db.representative import (
    MODE_OF,
    medoid_features,
    select_medoid,
    select_representative,
)


def entry(eid, a=5.0, b=None, c=None, *, angles=(90.0, 90.0, 90.0), source=None):
    cp = sorted([a, b or a, c or a], reverse=True) + sorted(angles, reverse=True)
    e = {"entry_id": eid, "cellpar": cp, "symbols": ["Si"], "cell": [[a, 0, 0]] * 3,
         "frac": [[0, 0, 0]], "elements": ["Si"]}
    if source:
        e["conventional_source"] = source
    return e


def test_single_entry_is_taken():
    rep = select_representative("m", [entry("only")])
    assert rep.entry_id == "only"
    assert rep.stats["selection"] == "single" and rep.mode == MODE_OF["single"]
    assert rep.stats["rep_mean_similarity"] == 1.0


def test_medoid_picks_the_central_entry():
    # odd count: along one dimension the medoid is the median, unique
    es = [entry("e1", 5.00), entry("e2", 5.05), entry("e3", 5.10), entry("e4", 6.5),
          entry("e5", 4.0)]
    rep = select_representative("m", es)
    assert rep.entry_id == "e2" and rep.stats["selection"] == "medoid"
    assert rep.stats["n_tied"] == 1


def test_even_count_on_a_line_is_a_tie():
    """Every point between the two middle values has the same distance sum."""
    es = [entry("e1", 5.00), entry("e2", 5.05), entry("e3", 5.10), entry("e4", 6.5)]
    rep = select_representative("m", es)
    assert rep.stats["n_tied"] == 2 and rep.entry_id == "e2"


def test_two_entries_tie_broken_by_lowest_entry_id():
    rep = select_representative("m", [entry("b", 5.0), entry("a", 5.3)])
    assert rep.entry_id == "a" and rep.stats["n_tied"] == 2


def test_exact_duplicates_prefer_a_nomad_cell_over_matid():
    es = [entry("a", source="matid"), entry("b"), entry("c", source="matid")]
    rep = select_representative("m", es)
    assert rep.entry_id == "b" and rep.stats["n_tied"] == 3


def test_tiny_angle_noise_does_not_dominate():
    """With RobustScaler a 1e-4 deg angle spread among few entries is blown up
    to the same weight as a real length difference; the fixed scaling is not."""
    es = [entry("e0", 4.90, angles=(90, 90, 90)),
          entry("e1", 5.00, angles=(90, 90, 90)),
          entry("e2", 5.02, angles=(90.0001, 90, 90)),
          entry("e3", 5.04, angles=(90, 90, 90)),
          entry("e4", 5.60, angles=(90.0001, 90, 90))]
    assert select_representative("m", es).entry_id == "e2"


def test_medoid_features_are_fixed_scale():
    f = medoid_features([[5.0, 5.0, 5.0, 90, 90, 90], [5.05, 5.0, 5.0, 91, 90, 90]])
    assert f[1, 0] - f[0, 0] == pytest.approx(np.log(1.01))
    assert f[1, 3] - f[0, 3] == pytest.approx(np.radians(1.0))


def test_large_material_goes_through_dbscan():
    rng = np.random.default_rng(0)
    es = [entry(f"e{i:02d}", 5.0 + 0.01 * rng.standard_normal()) for i in range(30)]
    es += [entry(f"x{i}", 7.0 + i) for i in range(3)]             # outliers
    rep = select_representative("m", es, min_samples=10)
    assert rep.stats["selection"] == "dbscan" and rep.mode == MODE_OF["dbscan"]
    assert rep.entry_id.startswith("e")


def test_degenerate_dbscan_falls_back_to_medoid():
    es = [entry(f"e{i:02d}", source="matid" if i < 3 else None) for i in range(12)]
    rep = select_representative("m", es, min_samples=10)       # all identical
    assert rep.stats["selection"] == "medoid" and rep.stats.get("dbscan_degenerate")
    assert rep.entry_id == "e03"                    # first with a NOMAD cell


def test_select_medoid_is_order_independent():
    es = [entry("c", 5.1), entry("a", 5.0), entry("b", 5.05), entry("d", 5.9)]
    i, _ = select_medoid(sorted(es, key=lambda e: e["entry_id"]))
    j, _ = select_medoid(sorted(es, key=lambda e: e["entry_id"], reverse=True))
    assert sorted(es, key=lambda e: e["entry_id"])[i]["entry_id"] == "b"
    assert sorted(es, key=lambda e: e["entry_id"], reverse=True)[j]["entry_id"] == "b"


def test_dbscan_pick_is_the_cluster_medoid_and_ignores_noise():
    """30 cluster entries spread along a; 4 noise entries far on one side.
    The old soft medoid (mean similarity to ALL entries) leaned towards the
    noise; the medoid of the cluster is the cluster's median entry."""
    es = [entry(f"e{i:02d}", 5.0 + 0.002 * i) for i in range(31)]     # median e15
    es += [entry(f"x{i}", 5.5 + 0.2 * i) for i in range(4)]
    rep = select_representative("m", es, min_samples=10)
    assert rep.stats["selection"] == "dbscan" and rep.mode == "dbscan-medoid"
    assert rep.entry_id == "e15"
    assert rep.stats["n_entries_clustered"] == 31


def test_dbscan_medoid_tie_prefers_nomad_cell_then_lowest_id():
    # two identical central entries; the MatID one has the lower entry_id
    es = [entry(f"e{i:02d}", 5.0 + 0.002 * i) for i in range(31) if i != 15]
    es += [entry("e15a", 5.03, source="matid"), entry("e15b", 5.03)]
    rep = select_representative("m", es, min_samples=10)
    assert rep.stats["selection"] == "dbscan" and rep.stats["n_tied"] == 2
    assert rep.entry_id == "e15b"


def test_mode_values():
    assert MODE_OF == {"dbscan": "dbscan-medoid", "medoid": "cellpar-medoid",
                       "single": "single-entry"}
