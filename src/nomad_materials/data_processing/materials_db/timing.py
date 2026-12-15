"""
Wall-clock timing for the materials pipeline (time.perf_counter).

One ``PipelineTimer`` per processing run. Two kinds of measurement:

  stage(name)       a top-level step. Stages are sequential and never nested,
                    so together with ``unaccounted_s`` they add up to the
                    total wall time of the run.
  item(stage, ...)  one unit of work inside a stage (a material, a structure).
                    Used for the per-item statistics in the summary.

Stage and item records are only kept in memory, nothing is logged per stage
or item: ``summary_fields()`` builds the content of the one INFO log
``'pipeline timing summary'`` the parser emits at the end (statistics and
slowest items come from the in-memory records). Overhead: two
perf_counter() calls and one small dict per measurement.
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager

# top-level stages grouped into the stages of the summary; every stage not
# listed here is reported under "between_stages"
STAGE_GROUPS = {
    "query": ("query_index", "query_fetch", "query_material_id_check",
              "query_accounting"),
    "representative": ("representative",),
    "mbtr": ("mbtr_setup", "mbtr"),
    "knn": ("knn_plan", "knn", "knn_thread_probe", "knn_write"),
}


def _round(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    return v


def stats(durations) -> dict:
    """count, total, mean, median, min, max of a list of seconds."""
    d = list(durations)
    out = {"count": len(d), "total_s": sum(d)}
    if d:
        out.update(mean_s=statistics.fmean(d), median_s=statistics.median(d),
                   min_s=min(d), max_s=max(d))
    return out


class PipelineTimer:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.stages: dict[str, float] = {}              # in execution order
        self.stage_fields: dict[str, dict] = {}
        self.items: dict[str, list[dict]] = defaultdict(list)
        self.counts: dict[str, dict] = {}               # e.g. counts["mbtr"]
        self.warnings: Counter = Counter()              # warning type -> count

    @contextmanager
    def stage(self, name: str, **fields):
        """Times a top-level stage. Yields a dict: fields added to it inside
        the block (e.g. counts known only at the end) are kept too."""
        info = dict(fields)
        t = time.perf_counter()
        try:
            yield info
        finally:
            dt = time.perf_counter() - t
            self.stages[name] = self.stages.get(name, 0.0) + dt
            self.stage_fields.setdefault(name, {}).update(info)

    @contextmanager
    def item(self, stage: str, **fields):
        """Times one unit of work inside ``stage``. Pass ``warmup=True`` for a
        call that includes one-off costs; it is kept out of the statistics."""
        info = dict(fields)
        t = time.perf_counter()
        try:
            yield info
        finally:
            self.record(stage, time.perf_counter() - t, **info)

    def record(self, stage: str, duration_s: float, **fields):
        """An item measured elsewhere (or apportioned, see pipeline.py)."""
        self.items[stage].append(dict(fields, duration_s=duration_s))

    def item_records(self) -> dict[str, list[dict]]:
        """Every item measurement, by stage (e.g. one per material): what the
        summary's statistics are computed from, for storing next to it."""
        return {stage: _round(list(recs)) for stage, recs in self.items.items()}

    def count_warning(self, kind: str):
        """Warnings stay individual log lines; the summary counts them by type."""
        self.warnings[kind] += 1

    def total(self) -> float:
        return time.perf_counter() - self.t0

    # ------------------------------------------------------------------ #
    def item_stats(self, stage: str, key: str = "material_id",
                   n_slowest: int = 3) -> dict:
        """Statistics of the items of ``stage``, warm-up calls excluded (and
        reported separately), plus the ``n_slowest`` items (all included)."""
        recs = self.items.get(stage, [])
        out = stats(r["duration_s"] for r in recs if not r.get("warmup"))
        warm = [r for r in recs if r.get("warmup")]
        if warm:
            out.update(warmup_count=len(warm),
                       warmup_s=sum(r["duration_s"] for r in warm),
                       warmup_ids=[r.get(key) for r in warm])
        if n_slowest:
            top = sorted(recs, key=lambda r: -r["duration_s"])[:n_slowest]
            out["slowest"] = [{key: r.get(key), "duration_s": r["duration_s"]}
                              for r in top]
        return out

    def summary_fields(self) -> dict:
        """Everything for the one 'pipeline timing summary' log."""
        st, f = self.stages, self.stage_fields
        grouped = {s for g in STAGE_GROUPS.values() for s in g}
        out: dict = {}

        if "query_fetch" in st:
            qi, qf = f.get("query_index", {}), f.get("query_fetch", {})
            qa = f.get("query_accounting", {})
            out["query"] = dict(
                stage_s=sum(st.get(s, 0.0) for s in STAGE_GROUPS["query"]),
                index_s=st.get("query_index", 0.0), fetch_s=st["query_fetch"],
                fetch_request_s=qf.get("request_s"),
                fetch_cache_and_parse_s=st["query_fetch"] - (qf.get("request_s") or 0),
                n_requests=(qi.get("n_requests") or 0) + (qf.get("n_requests") or 0),
                n_index_requests=qi.get("n_requests"),
                n_archive_requests=qf.get("n_requests"),
                n_entries_from_cache=qa.get("n_from_cache"),
                n_entries_from_network=qa.get("n_from_network"),
                # one index scan and mixed archive batches for all material_ids:
                # per-material times are shares of those requests
                per_material_apportioned=True,
                api=self.counts.get("api", {}),
                # index vs archive (vs recomputed) material_id, see pipeline.py
                material_ids=self.counts.get("material_ids", {}),
                # conventional cell per sampled entry: NOMAD's, else MatID's
                # (failed = not used); n_matid_computed_now = not from cache
                cells=self.counts.get("cells", {}),
                per_material=self.item_stats("query"))
        if "representative" in st:
            sel = self.counts.get("representative", {})
            out["representative"] = dict(
                stage_s=st["representative"],
                # which path picked the representative (representative.py)
                n_dbscan=sel.get("dbscan", 0), n_medoid=sel.get("medoid", 0),
                n_single=sel.get("single", 0),
                n_medoid_after_degenerate_dbscan=sel.get("dbscan_degenerate", 0),
                n_ties_broken=sel.get("ties_broken", 0),
                n_with_nomad_cell=sel.get("rep_cell_nomad", 0),
                n_with_matid_cell=sel.get("rep_cell_matid", 0),
                per_material=self.item_stats("representative", n_slowest=0))
        if "mbtr" in st:
            c = self.counts.get("mbtr", {})
            computed = self.items.get("mbtr", [])
            out["mbtr"] = dict(
                stage_s=st["mbtr"] + st.get("mbtr_setup", 0.0),
                setup_s=st.get("mbtr_setup"),
                compute_s=f["mbtr"].get("compute_s"),
                store_and_reuse_s=st["mbtr"] - (f["mbtr"].get("compute_s") or 0),
                n_materials=c.get("n_materials"), n_computed=c.get("computed"),
                n_reused=c.get("reused"), n_failed=c.get("failed"),
                n_failed_cached=c.get("failed_cached"),
                force_recompute=c.get("forced"),
                # per-structure statistics cover descriptor computations only
                # (new rows and new rejections); reused rows cost no compute
                timing_covers="computed only" if computed else
                "nothing computed (all reused or cached rejections): "
                "no per-structure timing; set force_recompute for a clean run",
                per_structure=self.item_stats("mbtr"))
        if "knn" in st:
            out["knn"] = dict(
                stats([st["knn"]]), plan_s=st.get("knn_plan"),
                write_s=st.get("knn_write"),
                **{k: v for k, v in f["knn"].items()},
                **{f"plan_{k}": v for k, v in f.get("knn_plan", {}).items()},
                blocks=self.counts.get("knn_blocks"),
                **{k: v for k, v in f.get("knn_thread_probe", {}).items()
                   if k not in f["knn"]})
        # extra fields of a stage (e.g. n_entries, n_figures) are kept
        out["between_stages"] = {s: dict(stats([v]), **f.get(s, {}))
                                 for s, v in st.items() if s not in grouped}
        out["stages_s"] = dict(st)
        out["warnings"] = dict(self.warnings)
        out["n_warnings"] = sum(self.warnings.values())
        total = self.total()
        out.update(total_s=total, stages_sum_s=sum(st.values()),
                   unaccounted_s=total - sum(st.values()))
        return _round(out)


# --------------------------------------------------------------------------- #
# what the kNN library can actually use
# --------------------------------------------------------------------------- #
def os_thread_count() -> int | None:
    """Threads of this process right now (Linux). OpenMP keeps its worker
    threads alive after a parallel region, so the increase across the kNN
    shows how many it really started."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


def _cgroup_cpu_limit() -> float | None:
    """CPU limit of the container (cgroup v2 cpu.max), None = no limit."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
    except (OSError, ValueError):
        return None
    return None if quota == "max" else int(quota) / int(period)


def knn_thread_info(n_threads_passed: int) -> dict:
    """Threading as the kNN backend sees it, not only what we pass."""
    info: dict = {"n_threads_passed": n_threads_passed, "cpu_count": os.cpu_count()}
    if hasattr(os, "sched_getaffinity"):
        info["cpu_affinity"] = len(os.sched_getaffinity(0))
    info["cgroup_cpu_limit"] = _cgroup_cpu_limit()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS"):
        info[var.lower()] = os.environ.get(var)
    try:
        import sparse_dot_topn
        from sparse_dot_topn.lib._sparse_dot_topn_core import _has_openmp_support
    except ImportError:
        # knn.topn_dot falls back to a scipy product: single-threaded
        info.update(knn_backend="scipy (sparse_dot_topn not installed)",
                    n_threads_effective=1)
    else:
        info.update(knn_backend=f"sparse_dot_topn {sparse_dot_topn.__version__}",
                    openmp_support=bool(_has_openmp_support),
                    # sp_matmul_topn: the OpenMP path (team size = n_threads,
                    # overriding OMP_NUM_THREADS) only for n_threads > 1 AND an
                    # OpenMP build; otherwise the sequential kernel
                    n_threads_effective=n_threads_passed
                    if (_has_openmp_support and n_threads_passed > 1) else 1)
    if "numba" in sys.modules:                   # only if something loaded it
        try:
            info["numba_threads"] = sys.modules["numba"].get_num_threads()
        except Exception:  # noqa: BLE001
            pass
    try:
        from threadpoolctl import threadpool_info
        for lib in threadpool_info():
            info[f"pool_{lib['internal_api']}_threads"] = lib["num_threads"]
    except Exception:  # noqa: BLE001  (threadpoolctl missing or failing)
        pass
    return info
