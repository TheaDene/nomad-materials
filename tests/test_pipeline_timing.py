"""MBTR counters, force_recompute and the timing summary (no network, fake MBTR)."""
import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("nomad")
from nomad_materials.data_processing.materials_db.pipeline import describe_all  # noqa: E402
from nomad_materials.data_processing.materials_db.representative import (  # noqa: E402
    Representative,
)
from nomad_materials.data_processing.materials_db.store import FeatureStore  # noqa: E402
from nomad_materials.data_processing.materials_db.timing import PipelineTimer  # noqa: E402

N_FEATURES = 4


class _Res:
    def __init__(self, row, reason=None):
        self.row, self.reason = row, reason


class FakeCalc:
    """'bad' materials are rejected like the bcc-K non-finite-descriptor case."""

    def __init__(self):
        self.calls = 0

    def describe(self, entry):
        self.calls += 1
        if entry["symbols"] == ["K", "K"]:
            return _Res(None, "non-finite-descriptor")
        return _Res(sp.csr_matrix(np.ones((1, N_FEATURES), np.float32)))


def _reps():
    def rep(mid, symbols):
        e = {"entry_id": f"e-{mid}", "symbols": symbols, "cell": [[1, 0, 0]] * 3,
             "frac": [[0, 0, 0]] * len(symbols), "elements": sorted(set(symbols))}
        return Representative(mid, e["entry_id"], 1, [e["entry_id"]], e)
    return {"a": rep("a", ["Si"]), "b": rep("b", ["Si", "Si"]),
            "k": rep("k", ["K", "K"])}


def _run(tmp_path, force=False):
    store = FeatureStore(tmp_path / "mbtr", "h", N_FEATURES)
    calc, timer, warnings = FakeCalc(), PipelineTimer(), []
    describe_all(_reps(), calc, store, log=lambda m: None, warn=warnings.append,
                 timer=timer, force=force)
    return calc, timer, warnings


def test_counters_add_up_and_cached_rejection_is_counted_as_failed(tmp_path):
    calc, timer, warnings = _run(tmp_path)
    assert timer.counts["mbtr"] == {"computed": 2, "reused": 0, "failed": 1,
                                         "failed_cached": 0, "n_materials": 3,
                                         "forced": False}
    calc, timer, warnings = _run(tmp_path)          # second run: all from the store
    c = timer.counts["mbtr"]
    assert calc.calls == 0
    assert (c["computed"], c["reused"], c["failed"], c["failed_cached"]) == (0, 2, 1, 1)
    assert c["computed"] + c["reused"] + c["failed"] == c["n_materials"]
    assert len(warnings) == 1 and "cached rejection" in warnings[0]
    assert timer.warnings == {"no MBTR: non-finite-descriptor": 1}


def test_force_recompute_ignores_the_store(tmp_path):
    _run(tmp_path)
    calc, timer, _ = _run(tmp_path, force=True)
    c = timer.counts["mbtr"]
    assert calc.calls == 3
    assert (c["computed"], c["reused"], c["failed"], c["failed_cached"]) == (2, 0, 1, 0)
    assert len(timer.items["mbtr"]) == 3


def test_summary_marks_reuse_and_is_one_dict(tmp_path):
    _run(tmp_path)
    timer = PipelineTimer()
    store = FeatureStore(tmp_path / "mbtr", "h", N_FEATURES)
    with timer.stage("mbtr"):
        describe_all(_reps(), FakeCalc(), store, log=lambda m: None,
                     warn=lambda m: None, timer=timer)
    timer.stage_fields["mbtr"]["compute_s"] = 0.0
    s = timer.summary_fields()
    assert s["mbtr"]["n_computed"] == 0 and s["mbtr"]["n_reused"] == 2
    assert s["mbtr"]["timing_covers"].startswith("nothing computed")
    assert s["mbtr"]["per_structure"]["count"] == 0
    assert s["warnings"] == {"no MBTR: non-finite-descriptor": 1}
    assert abs(s["total_s"] - s["stages_sum_s"] - s["unaccounted_s"]) < 1e-5


def test_timer_does_not_log_but_keeps_items_for_the_summary():
    import inspect

    assert "logger" not in inspect.signature(PipelineTimer).parameters
    timer = PipelineTimer()
    with timer.stage("mbtr"):
        for i, dt in enumerate((0.3, 0.1, 0.2)):
            timer.record("mbtr", dt, material_id=f"m{i}", warmup=i == 0)
    timer.stage_fields["mbtr"]["compute_s"] = 0.6
    s = timer.summary_fields()["mbtr"]["per_structure"]
    assert s["count"] == 2 and s["warmup_ids"] == ["m0"]
    assert [x["material_id"] for x in s["slowest"]] == ["m0", "m2", "m1"]


def test_api_requests_are_summed_per_endpoint_not_logged():
    import inspect

    from nomad_materials.parsers.materials_parser import MaterialsParser

    f = MaterialsParser._request_totals
    assert list(inspect.signature(f).parameters) == ["timer"]       # no logger
    timer = PipelineTimer()
    on_request = f(timer)
    for n in (3, 4):
        on_request(endpoint="entries/archive/query", required="system", n_hits=n,
                   response_bytes=100, duration_s=0.5)
    on_request(endpoint="entries/query", required="archive", n_hits=10,
               response_bytes=7, duration_s=1.0)
    api = timer.summary_fields() and timer.counts["api"]
    assert api["entries/archive/query (system)"] == {
        "n_requests": 2, "n_hits": 7, "response_bytes": 200, "duration_s": 1.0}
    assert api["entries/query"]["n_requests"] == 1
