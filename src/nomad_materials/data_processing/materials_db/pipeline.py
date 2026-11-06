"""
The materials pipeline the MaterialsQueryParser runs during processing.

For a list of material_ids:
  1. index    NOMAD search index -> entry ids of these materials; at most N
              per material (the N smallest entry ids: a reproducible sample)
  2. fetch    archives of those entries: conventional cell per entry (NOMAD's,
              else MatID from the representative run.system), symmetry,
              formula (nomad_data.ARCHIVE_REQUIRED)
  3. select   representative per material (representative.py: DBSCAN on the
              conventional-cell parameters, as analyze_material_similarity.py)
  4. mbtr     one structure at a time
  5. knn      k nearest neighbours among the materials of this run
  6. rows     one row per material, in the format of an augmented materials
              .db (see rows.py), which the parser turns into entries

With a persistent ``work`` directory, fetched archives and MBTRs are kept, so
reprocessing only fetches new entries and computes MBTRs for representatives
that changed.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

from .knn import Pool, knn_all
from .nomad_data import (archive_material_id, parse_hit, parse_system_hit,
                         representative_structure_json, unusable_reason)
from .representative import select_representative
from .rows import db_rows, knn_metadata
from .store import REJECTED, ROW, FeatureStore
from .timing import PipelineTimer, knn_thread_info, os_thread_count


# --------------------------------------------------------------------------- #
# 1. index
# --------------------------------------------------------------------------- #
class _Desc:
    """Max-heap item for heapq (which is a min-heap)."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __lt__(self, other):
        return self.v > other.v


def sample_index(pairs: Iterable[tuple[str, str]], max_per_material: int = 0):
    """(sample: material_id -> sorted entry ids, totals: material_id -> number
    of entries in NOMAD). A material keeps its N smallest entry ids: entry ids
    are hashes, so that is a reproducible random sample, independent of the
    order the API returns them in. 0 = keep all."""
    heaps: dict[str, list] = defaultdict(list)
    totals: dict[str, int] = defaultdict(int)
    seen = set()
    for eid, mid in pairs:
        if eid in seen:
            continue
        seen.add(eid)
        totals[mid] += 1
        h = heaps[mid]
        if not max_per_material or len(h) < max_per_material:
            heapq.heappush(h, _Desc(eid))
        elif eid < h[0].v:
            heapq.heapreplace(h, _Desc(eid))
    return {m: sorted(x.v for x in h) for m, h in heaps.items()}, dict(totals)


# --------------------------------------------------------------------------- #
# 2. fetch
# --------------------------------------------------------------------------- #
# unusable_reason's prefixes: the entry has no usable NOMAD conventional cell
NOMAD_CELL_UNUSABLE = ("no structure_conventional", "structure_conventional incomplete")
NO_NOMAD_CELL = "no NOMAD conventional cell; "       # prefix of MatID failures
OLD_MATID_FAILURE = "no conventional cell, MatID fallback:"   # caches before v2
SYSTEM_NOT_FETCHED = NO_NOMAD_CELL + "run.system not fetched"
NOT_RETURNED = "not returned by NOMAD"
NO_MATERIAL_ID = "no material_id in results"   # skip reason before grouping by query
ARCHIVE_ID_UNKNOWN = "?"
CELL_SOURCES = ("nomad", "matid")


def cell_source(r: dict) -> str | None:
    """'nomad' / 'matid' for a usable record (records cached before the
    source was stored are NOMAD cells unless marked 'matid'), None if skipped."""
    if r is None or r.get("skipped"):
        return None
    return r.get("conventional_source") or "nomad"


def failure_category(reason) -> str:
    """Short, countable form of a skip reason (exception text cut off)."""
    reason = reason if isinstance(reason, str) else "unusable"
    if reason.startswith(NO_NOMAD_CELL):
        return NO_NOMAD_CELL + reason[len(NO_NOMAD_CELL):].split(":")[0]
    return reason.split(":")[0] if reason.startswith("NOMAD") else reason


def _needs_matid(r: dict, method: str) -> bool:
    """No usable NOMAD cell and no MatID result computed with ``method``
    (cells and failures of other methods are recomputed)."""
    if r is None:
        return False
    sk = r.get("skipped")
    if sk:
        sk = str(sk)
        if sk.startswith(NOMAD_CELL_UNUSABLE):
            return True
        if sk.startswith((NO_NOMAD_CELL, OLD_MATID_FAILURE)):
            return r.get("matid_method") != method
        return False
    return r.get("conventional_source") == "matid" and r.get("matid_method") != method


def _matid_cells(fetch_system: Callable, eids: list[str], method: str, log) -> dict:
    """{entry_id: record with the MatID conventional cell, or a skip record
    with the reason} for entries without a usable NOMAD cell, computed from
    NOMAD's representative system (nomad_data.parse_system_hit). Entries whose
    request fails or that NOMAD does not return are left out (they keep their
    record and are tried again next time)."""
    from .nomad_api import TransientAPIError

    try:
        hits = fetch_system(eids)
    except TransientAPIError as exc:
        if len(eids) == 1:
            log(f"MatID cell: could not fetch run.system of {eids[0]} ({exc})")
            return {}
        out = {}
        for eid in eids:                 # isolate the entry NOMAD cannot return
            out.update(_matid_cells(fetch_system, [eid], method, log))
        return out
    out = {}
    for hit in hits:
        rec, reason = parse_system_hit(hit)
        eid = (rec or {}).get("entry_id") or hit.get("entry_id") or \
            ((hit.get("archive") or {}).get("metadata") or {}).get("entry_id")
        if eid in eids:
            out[eid] = (dict(rec, conventional_source="matid", matid_method=method)
                        if rec else
                        {"entry_id": eid, "skipped": NO_NOMAD_CELL + reason,
                         "matid_method": method, "material_id": archive_material_id(hit)})
    return out


def fetch_entries(fetch: Callable, ids: list[str], cache: Path, *, batch: int = 50,
                  min_batch: int = 5, log=print, fetch_system: Callable = None,
                  stats: dict = None) -> tuple[dict, dict]:
    """Records for ``ids`` (nomad_data.parse_hit), appended to ``cache`` batch
    by batch. Entries already in the cache are not fetched again; entries
    NOMAD did not return are not cached (asked again next time). When NOMAD
    times out (TransientAPIError), the batch size is halved, down to
    ``min_batch``. Archive-query DecodeErrors are retried with progressively
    smaller batches, down to one entry.

    Conventional cell per entry (with ``fetch_system``), AFTER all archives
    are in: NOMAD's structure_conventional if the entry has a usable one
    (conventional_source 'nomad'), otherwise one computed with MatID from the
    entry's representative run.system (_matid_cells, conventional_source
    'matid', with ``matid_method`` = material_ids.cell_method()). Cached
    MatID cells and failures are reused only if computed with the current
    method. Every sampled entry is used unless both fail.

    ``stats`` (optional dict) receives cells {nomad, matid, failed},
    n_matid_computed (this run), failures {category: [entry_id, ...]} and
    archive_material_ids. Returns (records by entry_id, {failure category:
    count} for the entries that are not used)."""
    from .nomad_api import ArchiveQueryDecodeError, TransientAPIError

    done: dict[str, dict] = {}
    if cache.exists():
        with open(cache) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("skipped") in (True, NO_MATERIAL_ID):
                        # older cache without a reason, or skipped only for
                        # a missing archive material_id (no longer a reason):
                        done.pop(r["entry_id"], None)   # fetch again once
                        continue
                    done[r["entry_id"]] = r         # later lines win
    todo = [e for e in ids if e not in done]
    not_returned = set()
    pos, size = 0, batch
    while pos < len(todo):
        chunk = todo[pos:pos + size]
        try:
            hits = fetch(chunk)
        except TransientAPIError as exc:
            if isinstance(exc, ArchiveQueryDecodeError) and len(chunk) == 1:
                eid = chunk[0]
                reason = "NOMAD archive query DecodeError"
                done[eid] = {"entry_id": eid, "skipped": reason}
                with open(cache, "a") as fh:
                    fh.write(json.dumps(done[eid]) + "\n")
                pos += 1
                log(f"skipping entry {eid}: {reason}")
                continue
            min_size = exc.minimum_batch_size or min_batch
            if size <= min_size:
                raise
            size = max(min_size, size // 2)
            log(f"NOMAD request failed for {len(chunk)} archives per request "
                f"({exc}); continuing with {size}")
            continue
        pos += len(chunk)
        got = {}
        for hit in hits:
            rec = parse_hit(hit)
            eid = (rec or {}).get("entry_id") or hit.get("entry_id") or \
                ((hit.get("archive") or {}).get("metadata") or {}).get("entry_id")
            if eid:
                got[eid] = rec or {"entry_id": eid, "skipped": unusable_reason(hit),
                                   "material_id": archive_material_id(hit)}
        lines = []
        for eid in chunk:
            if eid not in got:
                not_returned.add(eid)
                continue
            done[eid] = got[eid]
            lines.append(json.dumps(got[eid]))
        if lines:
            with open(cache, "a") as fh:
                fh.write("\n".join(lines) + "\n")
        log(f"fetched {pos}/{len(todo)} archives")

    # MatID cell for every entry without a usable NOMAD cell
    n_matid = 0
    if fetch_system:
        from .material_ids import cell_method
        method = cell_method()
        need = [e for e in ids if e not in not_returned and _needs_matid(done.get(e),
                                                                         method)]
        for i in range(0, len(need), batch):
            fixed = _matid_cells(fetch_system, need[i:i + batch], method, log)
            lines = []
            for e, r in fixed.items():
                done[e] = r
                lines.append(json.dumps(r))
                n_matid += not r.get("skipped")
            if lines:
                with open(cache, "a") as fh:
                    fh.write("\n".join(lines) + "\n")
        if need:
            log(f"MatID conventional cells: {n_matid} computed for {len(need)} entries "
                "without a NOMAD cell (or with a cell from an older MatID method)")

    want = set(ids)
    records = {e: r for e, r in done.items() if e in want and not r.get("skipped")}
    missing: dict[str, int] = defaultdict(int)
    failures: dict[str, list] = defaultdict(list)
    for e in sorted(want):
        if e in records:
            continue
        if e in not_returned:
            cat = NOT_RETURNED
        else:
            reason = done.get(e, {}).get("skipped")
            if fetch_system and str(reason).startswith(NOMAD_CELL_UNUSABLE):
                cat = SYSTEM_NOT_FETCHED      # MatID could not be tried (request)
            else:
                cat = failure_category(reason)
        missing[cat] += 1
        failures[cat].append(e)
    if stats is not None:
        n_by = defaultdict(int)
        for r in records.values():
            n_by[cell_source(r)] += 1
        stats["cells"] = {"nomad": n_by["nomad"], "matid": n_by["matid"],
                          "failed": len(want) - len(records)}
        stats["n_matid_computed"] = n_matid
        stats["failures"] = dict(failures)
        # archive material_id per sampled entry (None: not in the archive;
        # ARCHIVE_ID_UNKNOWN: skipped record from a cache written before the
        # archive id was kept)
        stats["archive_material_ids"] = {
            e: done[e].get("material_id", ARCHIVE_ID_UNKNOWN)
            for e in ids if e in done and e not in not_returned}
    return records, dict(missing)


# --------------------------------------------------------------------------- #
# 4. mbtr
# --------------------------------------------------------------------------- #
def structure_key(entry: dict) -> str:
    """Changes whenever the structure the MBTR is computed from changes."""
    payload = json.dumps([entry["symbols"], entry["cell"], entry["frac"]])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class EntryMBTR:
    """MBTRCalculator applied to a fetched entry (its conventional cell)."""

    def __init__(self, species):
        from .mbtr import MBTRCalculator
        self.calc = MBTRCalculator(species)
        self.species, self.hash = self.calc.species, self.calc.hash
        self.n_features, self.mbtr_config = self.calc.n_features, self.calc.mbtr_config

    def describe(self, entry):
        from .mbtr import atoms_from_representative_structure
        return self.calc.compute(atoms_from_representative_structure(
            representative_structure_json(entry)))


def resolve_species(spec: str, reps: dict) -> list[str]:
    """'observed' = the elements of these materials (fast); 'all' = 118
    elements; else a JSON file with a 'species' list."""
    if spec == "observed":
        return sorted({s for r in reps.values() for s in r.entry["symbols"]})
    if spec == "all":
        from ase.data import chemical_symbols
        return list(chemical_symbols[1:119])
    return json.loads(Path(spec).read_text())["species"]


def describe_all(reps: dict, calc, store: FeatureStore, *, log=print, warn=None,
                 timer: PipelineTimer = None, force: bool = False):
    """Make sure every representative has an MBTR row (or a recorded
    rejection) in the store; a row is reused when the representative is the
    same entry with the same structure. ``force`` ignores the store and
    computes every representative again (the new shard then supersedes the
    old records). Returns (materials with a vector, rejection reasons,
    number of descriptor computations).

    Counters (in ``timer.counts["mbtr"]``), with
    computed + reused + failed == len(reps):
      computed        new row
      reused          row from the store
      failed          no row: computed now and rejected/errored, or a
                      rejection cached in the store (failed_cached)
    ``timer`` times each computation (store writes and reuse are not part of
    the per-item time); the first computation is marked as warm-up."""
    from .mbtr import FAILED_PREFIX

    warn = warn or log
    timer = timer or PipelineTimer()
    cache = {} if force else store.state()
    with_vec, rejected, n_new = [], {}, 0
    n = {"computed": 0, "reused": 0, "failed": 0, "failed_cached": 0}
    with store.writer(time.time_ns() // 1000, "run", flush_every=50) as w:
        for mid in sorted(reps):
            rep = reps[mid]
            key = structure_key(rep.entry)
            rec = cache.get(mid)
            cached = (rec is not None and rec.kind in (ROW, REJECTED)
                      and rec.entry_id == rep.entry_id and rec.fingerprint == key
                      and not str(rec.reason or "").startswith(FAILED_PREFIX))
            if cached:
                ok, reason = rec.kind == ROW, rec.reason
            else:
                with timer.item("mbtr", material_id=mid, entry_id=rep.entry_id,
                                n_atoms=len(rep.entry["symbols"]),
                                warmup=n_new == 0) as t:
                    res = calc.describe(rep.entry)
                    t["nnz"] = int(res.row.nnz) if res.row is not None else 0
                    t["ok"] = res.row is not None
                n_new += 1
                ok, reason = res.row is not None, res.reason
                if ok:
                    w.add_row(mid, res.row, entry_id=rep.entry_id, fingerprint=key,
                              elements=rep.entry["elements"])
                elif not str(reason).startswith(FAILED_PREFIX):
                    # a property of the structure (filter): cached. Errors are not
                    # cached, so they are retried after a fix.
                    w.add_rejected(mid, reason, entry_id=rep.entry_id,
                                   fingerprint=key, elements=rep.entry["elements"])
            if ok:
                with_vec.append(mid)
                n["reused" if cached else "computed"] += 1
            else:
                rejected[mid] = reason
                n["failed"] += 1
                n["failed_cached"] += cached
                timer.count_warning("no MBTR: " + str(reason).split(":")[0])
                warn(f"no MBTR for {mid} (representative {rep.entry_id}): {reason}"
                     + (" [cached rejection]" if cached else ""))
    assert n["computed"] + n["reused"] + n["failed"] == len(reps)
    timer.counts["mbtr"] = dict(n, n_materials=len(reps), forced=force)
    log(f"MBTR for {len(reps)} materials: {n['computed']} computed, {n['reused']} "
        f"reused, {n['failed']} failed ({n['failed_cached']} of them cached "
        f"rejections){' [force_recompute]' if force else ''}")
    return with_vec, rejected, n_new


# --------------------------------------------------------------------------- #
# timing helpers
# --------------------------------------------------------------------------- #
def _n_requests(client) -> int:
    return getattr(client, "n_requests", 0)


def _timed_fetch(fn: Callable, client, kind: str, calls: list) -> Callable | None:
    """``fn`` that appends (entry ids, seconds, HTTP requests, kind) of every
    call to ``calls`` (also failed calls: they cost time too)."""
    if fn is None:
        return None

    def wrapped(ids):
        n0, t = _n_requests(client), time.perf_counter()
        try:
            return fn(ids)
        finally:
            calls.append((list(ids), time.perf_counter() - t,
                          _n_requests(client) - n0, kind))
    return wrapped


def _record_query_timings(timer: PipelineTimer, ids, sample, totals, groups, calls,
                          index_s: float) -> dict:
    """Per material_id query record. NOMAD is not queried per material: one
    index scan covers all material_ids and archive requests mix entries of
    several materials. So the time is APPORTIONED: index scan by the
    material's share of index hits, each archive request by its share of the
    entry ids in that request. Entry counts and cache hits are exact."""
    mid_of = {e: m for m, es in sample.items() for e in es}
    archive_s = defaultdict(float)
    n_req = defaultdict(int)
    fetched = set()
    for eids, dt, n_http, _kind in calls:
        fetched.update(eids)
        share = dt / len(eids) if eids else 0.0
        touched = set()
        for e in eids:
            m = mid_of.get(e)
            archive_s[m] += share
            touched.add(m)
        for m in touched:
            n_req[m] += n_http
    n_hits = sum(totals.values()) or 1
    out = {"n_from_cache": 0, "n_from_network": 0}
    for m in ids:
        es = sample.get(m, [])
        n_net = sum(1 for e in es if e in fetched)
        out["n_from_cache"] += len(es) - n_net
        out["n_from_network"] += n_net
        idx = index_s * totals.get(m, 0) / n_hits
        timer.record("query", idx + archive_s.get(m, 0.0), material_id=m,
                     apportioned=True, index_s=idx, archive_s=archive_s.get(m, 0.0),
                     n_entries_in_nomad=totals.get(m, 0), n_entries_sampled=len(es),
                     n_entries_used=len(groups.get(m, [])),
                     n_from_cache=len(es) - n_net, n_from_network=n_net,
                     n_archive_requests=n_req.get(m, 0))
    return out


def _check_material_ids(sample: dict, archive_ids: dict, cache: Path, client, timer,
                        log) -> dict:
    """Compare each sampled entry's archive material_id with the one it was
    queried for; for entries without one in the archive, recompute NOMAD's
    (material_ids.py, cached in ``cache``) and compare that. One INFO line
    per material with disagreements; counts in timer.counts["material_ids"]
    and the returned stage fields."""
    from .material_ids import computed_material_ids

    queried = {e: m for m, es in sample.items() for e in es}
    without = sorted(e for e, a in archive_ids.items() if a is None)
    computed = {}
    fetch = getattr(client, "fetch_representative_systems", None)
    if without and fetch is not None:
        computed = computed_material_ids(fetch, without, cache, log=log)
    c = defaultdict(int)
    per_material = defaultdict(lambda: defaultdict(list))
    for e, a in archive_ids.items():
        m = queried.get(e)
        c["n_entries_checked"] += 1
        if a == ARCHIVE_ID_UNKNOWN:
            c["n_archive_id_unknown"] += 1
        elif a is None:
            c["n_archive_id_missing"] += 1
            got = computed.get(e)
            if got is None:
                c["n_computed_not_available"] += 1
            elif got["computed_material_id"] is None:
                c["n_computed_failed"] += 1
            elif got["computed_material_id"] == m:
                c["n_computed_agree"] += 1
            else:
                c["n_computed_disagree"] += 1
                per_material[m]["computed"].append((e, got["computed_material_id"]))
        elif a == m:
            c["n_archive_agree"] += 1
        else:
            c["n_archive_disagree"] += 1
            per_material[m]["archive"].append((e, a))
    for m, kinds in sorted(per_material.items()):
        for kind, pairs in kinds.items():
            others = sorted({x for _, x in pairs})
            log(f"material_id disagreement for {m}: {len(pairs)} of "
                f"{len(sample.get(m, []))} sampled entries have {kind} material_id "
                f"{', '.join(others)} (kept under {m}; e.g. entry {pairs[0][0]})")
    c["n_materials_with_disagreement"] = len(per_material)
    timer.counts["material_ids"] = dict(c)
    return dict(c)


# --------------------------------------------------------------------------- #
def run_pipeline(work: Path, client, material_ids: Iterable[str], *, query: dict = None,
                 max_per_material: int = 200, k: int = 5, species: str = "observed",
                 min_samples: int = 10, make_calc: Callable = EntryMBTR, source: str = "",
                 log=print, warn=None, timer: PipelineTimer = None,
                 force_recompute: bool = False):
    """Returns (rows, metadata, report). ``rows`` is empty when none of the
    materials has a usable entry. ``timer`` (timing.PipelineTimer) receives
    the stage and per-item timings; the stages below are sequential.
    ``force_recompute`` computes every MBTR again instead of reusing stored
    rows (fetched archives are still reused)."""
    warn = warn or log
    timer = timer or PipelineTimer()
    t0 = time.perf_counter()
    with timer.stage("prepare"):
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        ids = sorted(set(material_ids))
        scan = {**(query or {}), "results.material.material_id": {"any": ids}}

    # 1. index: one paginated scan for all material_ids
    with timer.stage("query_index", n_material_ids=len(ids)) as t:
        n0 = _n_requests(client)
        sample, totals = sample_index(client.iter_index(scan), max_per_material)
        t.update(n_requests=_n_requests(client) - n0, n_hits=sum(totals.values()))
    index_s = timer.stages["query_index"]
    sample = {m: v for m, v in sample.items() if m in set(ids)}
    entry_ids = sorted(e for es in sample.values() for e in es)
    log(f"{sum(totals.get(m, 0) for m in sample)} entries in NOMAD for "
        f"{len(sample)}/{len(ids)} material_ids, {len(entry_ids)} used")

    # 2. fetch: archives in batches (cache in work/entries.jsonl)
    calls: list = []
    with timer.stage("query_fetch", n_entries_sampled=len(entry_ids)) as t:
        n0 = _n_requests(client)
        fstats: dict = {}
        records, missing = fetch_entries(
            _timed_fetch(client.fetch_archives, client, "archive", calls), entry_ids,
            work / "entries.jsonl", log=log,
            fetch_system=_timed_fetch(getattr(client, "fetch_systems", None), client,
                                      "system", calls),
            stats=fstats)
        req_s = sum(c[1] for c in calls)
        archive_ids = fstats.pop("archive_material_ids", {})
        failures = fstats.pop("failures", {})
        timer.counts["cells"] = dict(fstats["cells"],
                                     n_matid_computed_now=fstats["n_matid_computed"])
        t.update(n_requests=_n_requests(client) - n0, n_fetch_calls=len(calls),
                 request_s=req_s, n_matid_computed=fstats["n_matid_computed"])

    # material_id checks: the index (queried) id vs the archive's, and NOMAD's
    # id recomputed for entries whose archive has none (material_ids.py).
    # Informational: grouping is by the queried id either way.
    with timer.stage("query_material_id_check") as t:
        n0 = _n_requests(client)
        t.update(_check_material_ids(
            sample, archive_ids, work / "material_ids.jsonl", client, timer, log))
        t["n_requests"] = _n_requests(client) - n0

    with timer.stage("group_entries"):
        # by the material_id the entry was QUERIED for (search index). The
        # archive can disagree (stale index); its id is kept per entry as
        # archive_material_id, see _check_material_ids
        groups = defaultdict(list)
        for m, es in sample.items():
            for e in es:
                r = records.get(e)
                if r is not None:
                    groups[m].append(dict(r, material_id=m,
                                          archive_material_id=r.get("material_id"),
                                          conventional_source=cell_source(r)))
        # every entry with a cell (NOMAD's or MatID's) is used; only real
        # failures are reported, with a few example entry ids per reason
        if missing:
            timer.count_warning("sampled entries not used")
            warn(f"{sum(missing.values())} of {len(entry_ids)} sampled entries not "
                 "used (no conventional cell from NOMAD or MatID): " + "; ".join(
                     f"{n} x {r} (e.g. {', '.join(failures.get(r, [])[:3])})"
                     for r, n in sorted(missing.items(), key=lambda kv: -kv[1])))

    with timer.stage("query_accounting") as t:
        t.update(_record_query_timings(timer, ids, sample, totals, groups, calls,
                                       index_s))

    # 3. representative per material
    with timer.stage("representative", n_materials=len(groups)):
        reps = {}
        for i, (m, es) in enumerate(sorted(groups.items())):
            # first call imports scipy/sklearn: kept out of the statistics
            with timer.item("representative", material_id=m, n_structures=len(es),
                            warmup=i == 0):
                reps[m] = select_representative(m, es, min_samples=min_samples)
        sel = defaultdict(int)
        for r in reps.values():
            sel[r.stats["selection"]] += 1
            sel["ties_broken"] += r.stats.get("n_tied", 1) > 1
            sel["dbscan_degenerate"] += bool(r.stats.get("dbscan_degenerate"))
            sel["rep_cell_" + str(r.entry.get("conventional_source"))] += 1
        timer.counts["representative"] = dict(sel)
    report = {"n_material_ids": len(ids), "n_materials": len(reps),
              "n_entries_in_nomad": sum(totals.get(m, 0) for m in sample),
              "n_entries_sampled": len(entry_ids),
              "n_entries_used": sum(len(es) for es in groups.values()),
              "entries_not_used": missing}
    if not reps:
        return [], None, report

    # 4. mbtr
    with timer.stage("mbtr_setup") as t:      # dscribe import + descriptor setup
        calc = make_calc(resolve_species(species, reps))
        from .mbtr import DESCRIPTOR_VERSION, dscribe_version
        store = FeatureStore(work / f"mbtr-{calc.hash}", calc.hash, calc.n_features,
                             info={"species": calc.species,
                                   "mbtr_config": calc.mbtr_config,
                                   "descriptor_version": DESCRIPTOR_VERSION,
                                   "dscribe": dscribe_version()})
        t.update(n_species=len(calc.species), n_features=calc.n_features)
    with timer.stage("mbtr", n_representatives=len(reps)) as t:
        n_items = len(timer.items["mbtr"])
        with_vec, rejected, n_new = describe_all(reps, calc, store, log=log, warn=warn,
                                                 timer=timer, force=force_recompute)
        t.update(timer.counts["mbtr"],
                 compute_s=sum(r["duration_s"] for r in timer.items["mbtr"][n_items:]))

    # 5. knn
    neighbours = {}
    if len(with_vec) > 1:
        with timer.stage("knn_matrix") as t:
            X, _ = store.load_matrix(sorted(with_vec))
            pool = Pool(X, sorted(with_vec))
            t.update(shape=list(X.shape), nnz=int(X.nnz))
        threads = os.cpu_count() or 1
        os_threads_before = os_thread_count()
        with timer.stage("knn", k=k, shape=list(X.shape), nnz=int(X.nnz),
                         n_threads_passed=threads):
            neighbours = knn_all(pool, k, threads=threads).as_dict()
        with timer.stage("knn_thread_probe") as t:
            t.update(knn_thread_info(threads), os_threads_before_knn=os_threads_before,
                     os_threads_after_knn=os_thread_count())

    # 6. rows
    with timer.stage("rows"):
        built_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rep_info = {m: (r.entry_id, r.entry["elements"]) for m, r in reps.items()}
        rows = db_rows(reps, neighbours, rep_info, totals, built_at)
        meta = knn_metadata(k, calc, built_at, {"source": source, "query": query or {},
                                                "max_per_material": max_per_material})
        report.update(n_mbtr_computed=n_new, n_without_mbtr=len(rejected),
                      mbtr_problems={m: str(r) for m, r in rejected.items()},
                      n_with_neighbours=sum(1 for v in neighbours.values() if v),
                      seconds=round(time.perf_counter() - t0, 1))
    return rows, meta, report
