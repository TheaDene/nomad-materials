"""
Step 1 of the materials pipeline (layout.py): process_materials, per
material and independent of all other materials. It is two halves, so that
fetching (I/O, serial in production) and computing (CPU, parallel) can run
as separate activities:

fetch_materials (no structure computation)
  1. index    search index -> entry ids of these materials; at most N per
              material (the N smallest entry ids: a reproducible sample).
              Materials whose stored record was computed from the same
              sample and settings are skipped from here on
  2. fetch    ONE archive read per entry (nomad_data.ARCHIVE_REQUIRED):
              results.material.topology ("original" and "conventional cell"
              with its symmetry and Wyckoff sets), results.material.symmetry,
              formula

compute_materials (no network)
  3. structure per entry: from the topology's conventional cell when it
              has atoms and Wyckoff sets; otherwise all three from MatID on
              the topology's original structure; neither -> a failure
              (nomad_data.resolve_structure)
  4. select   representative per material (representative.py: DBSCAN on the
              conventional-cell parameters, as analyze_material_similarity.py)
              and its symmetry analysis -> material record (records.py)
  5. mbtr     of every representative, one structure at a time, into the
              feature store (store.py); rows are checked for |x|^2

A failing entry or material does not fail the run: it is listed in the
report's ``failures``.

Steps 2 and 3 of the pipeline (kNN, entries) are neighbours.py and
entries.py. ``run_pipeline`` runs steps 1 and 2 and returns one row per
material (rows.py), for scripts and tests.

With a persistent ``work`` directory, fetched archives and MatID structures
are kept, so reprocessing only fetches new entries. Records and MBTRs live
under the root (layout.MaterialsRoot); pointing every run at the same root
makes them shared. The feature store is keyed by the descriptor config hash,
which includes the species list ('all' by default; 'observed' is not
allowed, since it would differ between runs).
"""
from __future__ import annotations

import hashlib
import heapq
import json
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .layout import KNN_K
from .nomad_data import (
    FETCH_VERSION,
    parse_hit,
    representative_structure_json,
    resolve_structure,
)
from .representative import select_representative
from .store import REJECTED, ROW, FeatureStore
from .timing import PipelineTimer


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
NOT_RETURNED = "not returned by NOMAD"
DECODE_ERROR = "NOMAD archive query DecodeError"

# files in the work directory: fetched entries (fetch_entries) and MatID
# structures (resolve_entries). Caches written before FETCH_VERSION 2 used
# entries.jsonl with another format; they are not read.
FETCHED = "fetched.jsonl"
STRUCTURES = "matid_structures.jsonl"


def cell_source(r: dict) -> str | None:
    """'nomad' (archive) / 'matid' for a resolved entry, None for none."""
    if r is None or r.get("skipped"):
        return None
    return r.get("conventional_source") or "nomad"


def failure_category(reason) -> str:
    """Short, countable form of a skip reason (exception text cut off)."""
    reason = reason if isinstance(reason, str) else "unusable"
    if reason.startswith("MatID failed:"):
        return ":".join(reason.split(":")[:2])
    return reason


def _throttle(min_interval_s: float, sleep, clock):
    """before() waits until ``min_interval_s`` has passed since the last call."""
    last = [None]

    def before():
        if min_interval_s and last[0] is not None:
            wait = last[0] + min_interval_s - clock()
            if wait > 0:
                sleep(wait)
        last[0] = clock()
    return before


def fetch_entries(fetch: Callable, ids: list[str], cache: Path, *, batch: int = 50,  # noqa: PLR0912, PLR0915 - one step-by-step procedure
                  min_batch: int = 5, log=print, stats: dict = None,
                  min_interval_s: float = 0.0, sleep=time.sleep,
                  clock=time.monotonic) -> tuple[dict, dict]:
    """Fetched entries (nomad_data.parse_hit: one ARCHIVE_REQUIRED read per
    entry, no computation) for ``ids``, appended to ``cache`` batch by batch.
    Entries already in the cache (same FETCH_VERSION) are not fetched again;
    entries NOMAD did not return are not cached (asked again next time). When
    NOMAD times out (TransientAPIError), the batch size is halved, down to
    ``min_batch``. Archive-query DecodeErrors are retried with progressively
    smaller batches, down to one entry. ``min_interval_s``: at least this
    long between two requests (throttle).

    ``stats`` (optional dict) receives not_fetched {entry_id: reason} and
    archive_material_ids. Returns (fetched entries by entry_id, {reason:
    count} for the entries that could not be fetched)."""
    from .nomad_api import ArchiveQueryDecodeError, TransientAPIError

    def stamp(r):
        return dict(r, fetch_version=FETCH_VERSION)

    done: dict[str, dict] = {}
    if cache.exists():
        with open(cache) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("fetch_version") == FETCH_VERSION:
                        done[r["entry_id"]] = r         # later lines win
    todo = [e for e in ids if e not in done]
    not_returned = set()
    before_request = _throttle(min_interval_s, sleep, clock)
    pos, size = 0, batch
    while pos < len(todo):
        chunk = todo[pos:pos + size]
        before_request()
        try:
            hits = fetch(chunk)
        except TransientAPIError as exc:
            if isinstance(exc, ArchiveQueryDecodeError) and len(chunk) == 1:
                eid = chunk[0]
                done[eid] = stamp({"entry_id": eid, "skipped": DECODE_ERROR})
                with open(cache, "a") as fh:
                    fh.write(json.dumps(done[eid]) + "\n")
                pos += 1
                log(f"skipping entry {eid}: {DECODE_ERROR}")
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
            if rec and rec.get("entry_id"):
                got[rec["entry_id"]] = rec
        lines = []
        for eid in chunk:
            if eid not in got:
                not_returned.add(eid)
                continue
            done[eid] = stamp(got[eid])
            lines.append(json.dumps(done[eid]))
        if lines:
            with open(cache, "a") as fh:
                fh.write("\n".join(lines) + "\n")
        log(f"fetched {pos}/{len(todo)} archives")

    want = set(ids)
    records = {e: r for e, r in done.items() if e in want and not r.get("skipped")}
    not_fetched = {e: (NOT_RETURNED if e in not_returned
                       else done.get(e, {}).get("skipped") or NOT_RETURNED)
                   for e in sorted(want) if e not in records}
    missing: dict[str, int] = defaultdict(int)
    for reason in not_fetched.values():
        missing[failure_category(reason)] += 1
    if stats is not None:
        stats["not_fetched"] = not_fetched
        # archive material_id per fetched entry (None: not in the archive)
        stats["archive_material_ids"] = {e: records[e].get("material_id")
                                         for e in ids if e in records}
    return records, dict(missing)


def read_fetched(cache: Path, ids) -> dict:
    """The fetched entries of ``ids`` in a fetch_entries cache."""
    want, out = set(ids), {}
    if cache.exists():
        with open(cache) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if (r.get("fetch_version") == FETCH_VERSION
                            and r.get("entry_id") in want and not r.get("skipped")):
                        out[r["entry_id"]] = r
    return out


def resolve_entries(fetched: dict, ids: list[str], cache: Path | None = None, *,
                    log=print, stats: dict = None) -> tuple[dict, dict]:
    """Structure per fetched entry (nomad_data.resolve_structure): from the
    topology's conventional cell when it has atoms and Wyckoff sets, else all
    from MatID on the topology's original structure. MatID results (also
    failures) are cached in ``cache`` with material_ids.cell_method() and
    reused only with the same method.

    ``stats`` receives cells {nomad, matid, failed} and n_matid_computed.
    Returns (entries by entry_id, {entry_id: reason} for fetched entries
    without a structure)."""
    from .material_ids import cell_method

    method = cell_method()
    cached = _matid_cache(cache, method)
    entries, failed, lines, n_matid = {}, {}, [], 0
    for e in ids:
        f = fetched.get(e)
        if f is None:
            continue
        if f.get("archive_structure") or not f.get("original_atoms"):
            entry, reason = resolve_structure(f, method)       # no MatID
        elif e in cached:
            entry, reason = cached[e]
        else:
            entry, reason = resolve_structure(f, method)
            n_matid += 1
            lines.append(json.dumps({"entry_id": e, "matid_method": method,
                                     "entry": entry, "reason": reason}))
        if entry is None:
            failed[e] = reason
        else:
            entries[e] = entry
    if lines and cache is not None:
        with open(cache, "a") as fh:
            fh.write("\n".join(lines) + "\n")
    if n_matid:
        log(f"MatID structures: {n_matid} computed for entries whose topology has "
            "no conventional cell with atoms and Wyckoff sets")
    if stats is not None:
        n_by = defaultdict(int)
        for r in entries.values():
            n_by[cell_source(r)] += 1
        stats["cells"] = {"nomad": n_by["nomad"], "matid": n_by["matid"],
                          "failed": len(failed)}
        stats["n_matid_computed"] = n_matid
    return entries, failed


# --------------------------------------------------------------------------- #
# 4. mbtr
# --------------------------------------------------------------------------- #
def structure_key(entry: dict) -> str:
    """Changes whenever the structure the MBTR is computed from changes."""
    payload = json.dumps([entry["symbols"], entry["cell"], entry["frac"]])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class EntryMBTR:
    """MBTRCalculator applied to a fetched entry (its conventional cell).
    ``row_sq_norm``: |x|^2 of every row (k2 and k3 each l2-normalised), the
    equal-norm property the kNN's exactness rests on (knn.py)."""

    def __init__(self, species):
        from .mbtr import MBTRCalculator
        self.calc = MBTRCalculator(species)
        self.species, self.hash = self.calc.species, self.calc.hash
        self.n_features, self.mbtr_config = self.calc.n_features, self.calc.mbtr_config
        self.row_sq_norm = 2.0 if self.mbtr_config["normalization"] == "l2" else None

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


NORM_TOLERANCE = 1e-4
# MBTR rows are saved to the store in shards of this many: after a crash,
# the materials of the saved shards are not computed again
MBTR_FLUSH_EVERY = 50


def row_sq_norm(row) -> float:
    return float(np.dot(row.data.astype(np.float64), row.data.astype(np.float64)))


def norm_ok(row, calc) -> bool:
    """|x|^2 of a new row matches calc.row_sq_norm (if the calculator states
    one): every row must have the same norm for the kNN to be exact."""
    expected = getattr(calc, "row_sq_norm", None)
    return expected is None or abs(row_sq_norm(row) - expected) <= NORM_TOLERANCE


def describe_all(reps: dict, calc, store: FeatureStore, *, log=print, warn=None,
                 timer: PipelineTimer = None, force: bool = False,
                 seconds_of: dict | None = None):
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
    the per-item time); the first computation is marked as warm-up.
    ``seconds_of`` {structure_key: seconds}: rows ``calc`` only hands over
    (computed by compute workers) are timed with their workers' seconds."""
    from .mbtr import FAILED_PREFIX

    warn = warn or log
    timer = timer or PipelineTimer()
    cache = {} if force else store.state()
    with_vec, rejected, n_new = [], {}, 0
    n = {"computed": 0, "reused": 0, "failed": 0, "failed_cached": 0}
    # unique tag: runs of other files may write to a shared store at the same time
    tag = f"run-{uuid.uuid4().hex[:12]}"
    with store.writer(time.time_ns() // 1000, tag,
                      flush_every=MBTR_FLUSH_EVERY) as w:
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
                t_start = time.perf_counter()
                res = calc.describe(rep.entry)
                dt = (seconds_of or {}).get(key)
                if dt is None:
                    dt = time.perf_counter() - t_start
                timer.record("mbtr", dt,
                             material_id=mid, entry_id=rep.entry_id,
                             n_atoms=len(rep.entry["symbols"]), warmup=n_new == 0,
                             nnz=int(res.row.nnz) if res.row is not None else 0,
                             ok=res.row is not None)
                n_new += 1
                ok, reason = res.row is not None, res.reason
                if ok and not norm_ok(res.row, calc):
                    # not cached (FAILED_PREFIX): a code problem, not a
                    # property of the structure
                    ok, reason = False, (f"{FAILED_PREFIX}: |x|^2 = "
                                         f"{row_sq_norm(res.row):.6g}, expected "
                                         f"{calc.row_sq_norm}")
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


def _check_material_ids(sample: dict, archive_ids: dict, timer, log) -> dict:
    """Compare each sampled entry's archive material_id with the one it was
    queried for (search index). Informational: grouping is by the queried id
    either way. One INFO line per material with disagreements; counts in
    timer.counts["material_ids"] and the returned stage fields. Entries
    without a material_id in their archive are only counted (NOMAD's id is
    not recomputed)."""
    queried = {e: m for m, es in sample.items() for e in es}
    c = defaultdict(int)
    per_material = defaultdict(list)
    for e, a in archive_ids.items():
        m = queried.get(e)
        c["n_entries_checked"] += 1
        if a is None:
            c["n_archive_id_missing"] += 1
        elif a == m:
            c["n_archive_agree"] += 1
        else:
            c["n_archive_disagree"] += 1
            per_material[m].append((e, a))
    for m, pairs in sorted(per_material.items()):
        others = sorted({x for _, x in pairs})
        log(f"material_id disagreement for {m}: {len(pairs)} of "
            f"{len(sample.get(m, []))} sampled entries have archive material_id "
            f"{', '.join(others)} (kept under {m}; e.g. entry {pairs[0][0]})")
    c["n_materials_with_disagreement"] = len(per_material)
    timer.counts["material_ids"] = dict(c)
    return dict(c)


# --------------------------------------------------------------------------- #
def _prepare(root, settings, warn, timer):
    from .layout import MaterialsRoot, MaterialsSettings

    settings = settings or MaterialsSettings()
    root = root if isinstance(root, MaterialsRoot) else MaterialsRoot(root)
    if settings.species == "observed":
        raise ValueError("species 'observed' depends on the materials of a run: "
                         "use 'all' or a species file")
    return root, settings, timer or PipelineTimer()


def fetch_materials(client, material_ids: Iterable[str], root, settings=None, *,
                    work: Path, log=print, warn=None, timer: PipelineTimer = None,
                    min_interval_s: float = 0.0) -> dict:
    """First half of step 1 (layout.py): I/O only, no structure computation.
    In production it runs one chunk at a time (shared disk).

    For each material_id: its entries (index), a sample of at most
    ``max_per_material`` of them; materials whose stored record was computed
    from the same sample and settings (records.fingerprint) are not fetched;
    the others' entries are fetched (one archive read per entry) into
    ``work``/FETCHED. Then the material_id check (material_ids.py).

    Returns the fetch result for compute_materials: plain JSON (material
    ids, sample, totals, fingerprints, unchanged, todo, not_fetched, the
    request timings), so it can be stored between the two."""
    from .records import fingerprint

    root, settings, timer = _prepare(root, settings, warn, timer)
    warn = warn or log
    with timer.stage("prepare"):
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        ids = sorted(set(material_ids))
        scan = {**(settings.query or {}), "results.material.material_id": {"any": ids}}

    # 1. index: one paginated scan for all material_ids
    with timer.stage("query_index", n_material_ids=len(ids)) as t:
        n0 = _n_requests(client)
        sample, totals = sample_index(client.iter_index(scan),
                                      settings.max_per_material)
        t.update(n_requests=_n_requests(client) - n0, n_hits=sum(totals.values()))
    index_s = timer.stages["query_index"]
    sample = {m: v for m, v in sample.items() if m in set(ids)}

    # unchanged materials: same sampled entries and settings as their record
    with timer.stage("records_check") as t:
        stored = root.records.get_many(sample)
        fps = {m: fingerprint(es, settings) for m, es in sample.items()}
        unchanged = {m for m, r in stored.items()
                     if not settings.force_recompute and r.get("fingerprint") == fps[m]}
        t.update(n_unchanged=len(unchanged), n_stored=len(stored))
    todo = {m: es for m, es in sample.items() if m not in unchanged}
    # material by material: sources that store a material's entries together
    # (the local download, NOMAD per material) read each part only once
    entry_ids = [e for m in sorted(todo) for e in sorted(todo[m])]
    log(f"{sum(totals.get(m, 0) for m in sample)} entries in NOMAD for "
        f"{len(sample)}/{len(ids)} material_ids; {len(unchanged)} unchanged, "
        f"{len(entry_ids)} entries of {len(todo)} materials to fetch")

    # 2. fetch: one archive read per entry, in batches (cache in work)
    calls: list = []
    with timer.stage("query_fetch", n_entries_sampled=len(entry_ids)) as t:
        n0 = _n_requests(client)
        fstats: dict = {}
        records, _ = fetch_entries(
            _timed_fetch(client.fetch_archives, client, "archive", calls), entry_ids,
            work / FETCHED, log=log, stats=fstats, min_interval_s=min_interval_s)
        t.update(n_requests=_n_requests(client) - n0, n_fetch_calls=len(calls),
                 request_s=sum(c[1] for c in calls),
                 n_not_fetched=len(fstats["not_fetched"]))

    # reported, not resolved: topology labels not where expected, and
    # results.material.symmetry vs the conventional cell's symmetry
    order = {e: r["topology_order_unexpected"] for e, r in sorted(records.items())
             if r.get("topology_order_unexpected")}
    disagree = [{"entry_id": e, **r["symmetry_disagreement"]}
                for e, r in sorted(records.items()) if r.get("symmetry_disagreement")]
    if order:
        timer.count_warning("topology labels not at the expected position")
        warn(f"{len(order)} entries have topology labels elsewhere than expected "
             "('original' first, 'conventional cell' last; selected by label): "
             + "; ".join(f"{e}: {', '.join(v)}" for e, v in list(order.items())[:3]))
    if disagree:
        timer.count_warning("results.material.symmetry disagrees with the "
                            "conventional cell")
        warn(f"{len(disagree)} entries: space group of results.material.symmetry "
             "differs from the conventional cell's (not resolved; the "
             "conventional cell's is used): " + "; ".join(
                 f"{d['entry_id']}: {d['material']} vs {d['conventional_cell']}"
                 for d in disagree[:3]))

    # material_id check: the index (queried) id vs the archive's.
    # Informational: grouping is by the queried id either way.
    with timer.stage("query_material_id_check") as t:
        t.update(_check_material_ids(todo, fstats["archive_material_ids"], timer, log))

    return {"material_ids": ids, "sample": sample, "totals": totals,
            "fingerprints": fps, "unchanged": sorted(unchanged), "todo": todo,
            "not_fetched": fstats["not_fetched"],
            "topology_order_unexpected": order, "symmetry_disagreements": disagree,
            "calls": [[list(c[0]), c[1], c[2], c[3]] for c in calls],
            "index_s": index_s}


def _matid_cache(cache: Path | None, method: str) -> dict:
    """{entry_id: (entry, reason)} of the MatID results cached with ``method``."""
    cached: dict = {}
    if cache is not None and cache.exists():
        with open(cache) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("matid_method") == method:
                        cached[r["entry_id"]] = (r.get("entry"), r.get("reason") or "")
    return cached


# the MBTR calculator of a compute worker process (init_compute_worker)
_WORKER_CALC = None


def init_compute_worker(make_calc, species):
    """Initializer of a compute worker process: one MBTR calculator."""
    global _WORKER_CALC  # noqa: PLW0603 - lazily filled module cache
    _WORKER_CALC = make_calc(species)


def _entry_structures(task: dict, out: dict) -> list[dict]:
    """The structure of every fetched entry of the material (archive cell,
    cached MatID result, else MatID now), with the bookkeeping in ``out``;
    times the whole step (seconds.structures) and each MatID call
    (matid_entry_s, summed in seconds.matid)."""
    m, method = task["material_id"], task["method"]
    entries = []
    t_structures = time.perf_counter()
    for e in task["entry_ids"]:
        f = task["fetched"].get(e)
        if f is None:
            continue
        if f.get("archive_structure") or not f.get("original_atoms"):
            entry, reason = resolve_structure(f, method)
        elif e in task["matid_cached"]:
            entry, reason = task["matid_cached"][e]
        else:
            t = time.perf_counter()
            entry, reason = resolve_structure(f, method)
            out["matid_entry_s"].append(time.perf_counter() - t)
            out["n_matid"] += 1
            out["matid_lines"].append({"entry_id": e, "matid_method": method,
                                       "entry": entry, "reason": reason})
        if entry is None:
            out["no_structure"][e] = reason
            continue
        out["cells"][cell_source(entry)] += 1
        out["used"].append(e)
        entries.append(dict(entry, material_id=m,
                            archive_material_id=entry.get("material_id")))
    out["seconds"]["structures"] = time.perf_counter() - t_structures
    if out["matid_entry_s"]:
        out["seconds"]["matid"] = sum(out["matid_entry_s"])
    return entries


def compute_material(task: dict, calc=None) -> dict:
    """One changed material from its fetched entries to its record and MBTR
    row: the structure of every entry (archive, else MatID; cached MatID
    results in ``task["matid_cached"]``), the representative, the record
    (with its symmetry), and the MBTR row unless the store has it
    (``task["mbtr_cached"]``). Writes nothing; picklable in and out, so it
    runs in a compute worker process (calc: _WORKER_CALC) or in-process.

    A failing step ends the material with ``failure`` {stage, reason}."""
    from .layout import MaterialsSettings
    from .mbtr import FAILED_PREFIX
    from .records import make_record, representative_from_record

    calc = calc if calc is not None else _WORKER_CALC
    m = task["material_id"]
    settings = MaterialsSettings.from_dict(task["settings"])
    out = {"material_id": m, "matid_lines": [], "n_matid": 0, "no_structure": {},
           "cells": {"nomad": 0, "matid": 0}, "used": [], "record": None,
           "failure": None, "selection": None, "rep_cell": None, "mbtr": None,
           "seconds": {}, "matid_entry_s": [], "warnings": []}
    entries = _entry_structures(task, out)
    if not entries:
        return out
    t = time.perf_counter()
    try:
        rep = select_representative(m, entries, min_samples=settings.min_samples)
    except Exception as exc:  # noqa: BLE001  (one material, not the run)
        out["failure"] = {"stage": "representative",
                          "reason": f"{type(exc).__name__}: {exc}"}
        return out
    out["seconds"]["representative"] = time.perf_counter() - t
    out["selection"] = {"selection": rep.stats["selection"],
                        "ties_broken": rep.stats.get("n_tied", 1) > 1,
                        "dbscan_degenerate": bool(rep.stats.get("dbscan_degenerate"))}
    out["rep_cell"] = rep.entry.get("conventional_source")
    t = time.perf_counter()
    try:
        record = make_record(rep, task["n_total"], task["fingerprint"],
                             engine=settings.symmetry_engine, source=task["source"],
                             built_at=task["built_at"], warn=out["warnings"].append)
    except Exception as exc:  # noqa: BLE001
        out["failure"] = {"stage": "record", "reason": f"{type(exc).__name__}: {exc}"}
        return out
    out["seconds"]["symmetry"] = time.perf_counter() - t
    out["record"] = record
    # the MBTR row, unless the store has it for this entry and structure
    if calc is not None:
        r = representative_from_record(record)
        key = structure_key(r.entry)
        if not _row_reusable(task.get("mbtr_cached"), r.entry_id, key, task["force"]):
            t = time.perf_counter()
            try:
                res = calc.describe(r.entry)
                out["mbtr"] = {"key": key, "row": res.row, "reason": res.reason}
            except Exception as exc:  # noqa: BLE001
                reason = f"{FAILED_PREFIX}: {type(exc).__name__}: {exc}"
                out["mbtr"] = {"key": key, "row": None, "reason": reason}
            out["seconds"]["mbtr"] = time.perf_counter() - t
    return out


def _row_reusable(cached: dict | None, entry_id: str, key: str, force: bool) -> bool:
    """The feature store's row (or cached rejection) is still valid: same
    representative entry and structure, and not a failed computation."""
    from .mbtr import FAILED_PREFIX

    return (cached is not None and not force and cached["entry_id"] == entry_id
            and cached["fingerprint"] == key
            and not str(cached.get("reason") or "").startswith(FAILED_PREFIX))


def _store_cached(rec) -> dict | None:
    """A feature-store record as compute tasks take it (picklable)."""
    if rec is None or rec.kind not in (ROW, REJECTED):
        return None
    return {"entry_id": rec.entry_id, "fingerprint": rec.fingerprint,
            "reason": rec.reason}


def compute_mbtr(task: dict, calc=None) -> dict:
    """The MBTR row of an unchanged material whose row is missing (its
    representative from its stored record): in a compute worker process
    (calc: _WORKER_CALC) or in-process."""
    from .mbtr import FAILED_PREFIX

    calc = calc if calc is not None else _WORKER_CALC
    t = time.perf_counter()
    try:
        res = calc.describe(task["entry"])
        mbtr = {"key": task["key"], "row": res.row, "reason": res.reason}
    except Exception as exc:  # noqa: BLE001
        mbtr = {"key": task["key"], "row": None,
                "reason": f"{FAILED_PREFIX}: {type(exc).__name__}: {exc}"}
    return {"material_id": task["material_id"], "mbtr": mbtr,
            "seconds": {"mbtr": time.perf_counter() - t}}


class _Precomputed:
    """The calculator describe_all sees: rows computed by the compute
    workers are returned as they are, anything else is computed here."""

    def __init__(self, calc, rows: dict):
        self.calc, self.rows = calc, rows
        for name in ("species", "hash", "n_features", "mbtr_config", "row_sq_norm"):
            if hasattr(calc, name):
                setattr(self, name, getattr(calc, name))

    def describe(self, entry):
        got = self.rows.get(structure_key(entry))
        if got is None:
            return self.calc.describe(entry)

        class _R:
            row, reason = got["row"], got["reason"]
        return _R()


def compute_materials(fetched: dict, root, settings=None, *, work: Path,  # noqa: PLR0912, PLR0915 - one step-by-step procedure
                      make_calc: Callable = EntryMBTR, source: str = "", log=print,
                      warn=None, timer: PipelineTimer = None, processes: int = 0,
                      material_timeout_s: float | None = None) -> dict:
    """Second half of step 1 (layout.py): CPU only, no network, any subset
    of materials in parallel with any other. ``fetched`` is fetch_materials'
    result, ``work`` the same directory (the fetched entries).

    Every changed material is one task (compute_material: entry structures,
    representative, record with symmetry, MBTR row). ``processes`` > 0 runs
    the tasks in that many worker processes (process_pool.TimeoutPool): on
    their main thread, beside the GIL, and a material that takes longer
    than ``material_timeout_s`` is stopped (its worker killed) and listed as
    a failure (stage compute) while the others go on. 0: in this process,
    without timeout. This process then writes everything: MatID cache,
    records, MBTR rows (describe_all, with the workers' rows). Unchanged
    materials only get their n_entries updated, and an MBTR if the feature
    store has none.

    A material or entry that fails does not fail the run: it is listed in
    the report's ``failures`` ({material_id, entry_id, stage, reason}).
    Returns the report (counts, problems, failures, ``descriptor_hash``)."""
    import dataclasses

    from .jsonstore import new_generation, new_tag
    from .material_ids import cell_method
    from .records import representative_from_record

    root, settings, timer = _prepare(root, settings, warn, timer)
    warn = warn or log
    t0 = time.perf_counter()
    work = Path(work)
    ids = list(fetched["material_ids"])
    sample, totals, fps = fetched["sample"], fetched["totals"], fetched["fingerprints"]
    todo, unchanged = fetched["todo"], set(fetched["unchanged"])
    entry_ids = [e for m in sorted(todo) for e in sorted(todo[m])]
    material_of = {e: m for m, es in todo.items() for e in es}
    failures: list[dict] = []

    def fail(stage, reason, material_id=None, entry_id=None):
        failures.append({"material_id": material_id or material_of.get(entry_id),
                         "entry_id": entry_id, "stage": stage, "reason": str(reason)})

    # the MBTR calculator here (store layout, and rows the workers did not
    # compute); the workers build their own
    with timer.stage("mbtr_setup") as t:      # dscribe import + descriptor setup
        species = resolve_species(settings.species, {})
        calc = make_calc(species)
        store = root.features(calc)
        t.update(n_species=len(calc.species), n_features=calc.n_features)

    # 3.-5. one task per changed material
    method = cell_method()
    built_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    store_state = {} if settings.force_recompute else store.state()
    with timer.stage("materials", n_materials=len(todo), processes=processes) as t:
        fetched_entries = read_fetched(work / FETCHED, entry_ids)
        matid_cached = _matid_cache(work / STRUCTURES, method)
        tasks = []
        for m in sorted(todo):
            es = sorted(todo[m])
            c = store_state.get(m)
            tasks.append({
                "material_id": m, "entry_ids": es,
                "fetched": {e: fetched_entries[e] for e in es if e in fetched_entries},
                "matid_cached": {e: matid_cached[e] for e in es if e in matid_cached},
                "method": method, "settings": dataclasses.asdict(settings),
                "n_total": totals.get(m, 0), "fingerprint": fps[m], "source": source,
                "built_at": built_at, "force": settings.force_recompute,
                "mbtr_cached": _store_cached(c)})
        # unchanged materials whose MBTR row is missing: their row is
        # computed in the workers too (from the stored record)
        stored = root.records.get_many(unchanged)
        mbtr_tasks = []
        for m in sorted(set(stored) & unchanged):
            r = representative_from_record(stored[m])
            key = structure_key(r.entry)
            if not _row_reusable(_store_cached(store_state.get(m)), r.entry_id, key,
                                 settings.force_recompute):
                mbtr_tasks.append({"material_id": m, "entry": r.entry, "key": key})
        results: dict = {}
        unchanged_rows: dict = {}             # material_id -> compute_mbtr result
        not_computed: set = set()             # unchanged materials that timed out
        if processes > 0 and (tasks or mbtr_tasks):
            from .process_pool import TimeoutPool

            with TimeoutPool(processes, initializer=init_compute_worker,
                             initargs=(make_calc, species),
                             timeout_s=material_timeout_s) as pool:
                for res in pool.run(compute_material, tasks):
                    m = res.task["material_id"]
                    if res.ok:
                        results[m] = res.value
                    else:
                        fail("compute", res.error, material_id=m)
                        timer.count_warning("compute: " + res.error.split(" ")[0])
                        warn(f"material {m} not computed: {res.error}")
                for res in pool.run(compute_mbtr, mbtr_tasks):
                    m = res.task["material_id"]
                    if res.ok:
                        unchanged_rows[m] = res.value
                    else:
                        not_computed.add(m)
                        fail("compute", res.error, material_id=m)
                        timer.count_warning("compute: " + res.error.split(" ")[0])
                        warn(f"MBTR of {m} not computed: {res.error}")
                t["n_workers_replaced"] = pool.n_replaced
        else:
            for task in tasks:
                results[task["material_id"]] = compute_material(task, calc)
            for task in mbtr_tasks:
                unchanged_rows[task["material_id"]] = compute_mbtr(task, calc)
        t["n_failed"] = len(tasks) - len(results) + len(not_computed)
        t["n_unchanged_mbtr"] = len(mbtr_tasks)

    # what the tasks found, in material order
    lines, sel = [], defaultdict(int)
    cells = {"nomad": 0, "matid": 0, "failed": 0}
    n_matid, used, no_structure, new_records, mbtr_rows = 0, {}, {}, {}, {}
    seconds = defaultdict(float)
    for i, m in enumerate(sorted(results)):
        r = results[m]
        lines += r["matid_lines"]
        n_matid += r["n_matid"]
        for k in ("nomad", "matid"):
            cells[k] += r["cells"][k]
        cells["failed"] += len(r["no_structure"])
        no_structure.update(r["no_structure"])
        used[m] = r["used"]
        for w in r["warnings"]:
            warn(w)
        extra = {
            "representative": {"n_structures": len(r["used"])},
            "structures": {"n_entries_sampled": len(todo.get(m, ())),
                           "n_entries_fetched": sum(e in fetched_entries
                                                    for e in todo.get(m, ())),
                           "n_entries_used": len(r["used"]),
                           "n_matid": r["n_matid"]},
            "matid": {"n_matid": r["n_matid"],
                      "entry_s": r.get("matid_entry_s", [])},
        }
        for stage, s in r["seconds"].items():
            seconds[stage] += s
            if stage != "mbtr":
                timer.record(stage, s, material_id=m, warmup=i == 0,
                             **extra.get(stage, {}))
        if r["selection"]:
            sel[r["selection"]["selection"]] += 1
            sel["ties_broken"] += r["selection"]["ties_broken"]
            sel["dbscan_degenerate"] += r["selection"]["dbscan_degenerate"]
            sel["rep_cell_" + str(r["rep_cell"])] += 1
        if r["failure"]:
            fail(r["failure"]["stage"], r["failure"]["reason"], material_id=m)
        if r["record"] is not None:
            new_records[m] = r["record"]
        if r["mbtr"] is not None:
            mbtr_rows[r["mbtr"]["key"]] = dict(r["mbtr"],
                                               seconds=r["seconds"].get("mbtr"))
    for r in unchanged_rows.values():
        mbtr_rows[r["mbtr"]["key"]] = dict(r["mbtr"], seconds=r["seconds"]["mbtr"])
    if lines:
        with open(work / STRUCTURES, "a") as fh:
            fh.write("\n".join(json.dumps(x) for x in lines) + "\n")
    if n_matid:
        log(f"MatID structures: {n_matid} computed for entries whose topology has "
            "no conventional cell with atoms and Wyckoff sets")
    timer.counts["cells"] = dict(cells, n_matid_computed_now=n_matid)
    timer.counts["representative"] = dict(sel)
    # CPU time of the representative selections, summed over the workers
    timer.stages["representative"] = seconds["representative"]

    with timer.stage("group_entries"):
        groups = {m: es for m, es in used.items() if es}
        not_used = {**fetched["not_fetched"], **no_structure}
        for e, reason in sorted(fetched["not_fetched"].items()):
            fail("fetch", reason, entry_id=e)
        for e, reason in sorted(no_structure.items()):
            fail("structure", reason, entry_id=e)
        missing: dict[str, int] = defaultdict(int)
        examples: dict[str, list] = defaultdict(list)
        for e, reason in sorted(not_used.items()):
            cat = failure_category(reason)
            missing[cat] += 1
            examples[cat].append(e)
        # every entry with a structure (archive or MatID) is used; only real
        # failures are reported, with a few example entry ids per reason
        if missing:
            timer.count_warning("sampled entries not used")
            warn(f"{sum(missing.values())} of {len(entry_ids)} sampled entries not "
                 "used (no structure from the archive or MatID): " + "; ".join(
                     f"{n} x {r} (e.g. {', '.join(examples[r][:3])})"
                     for r, n in sorted(missing.items(), key=lambda kv: -kv[1])))

    with timer.stage("query_accounting") as t:
        t.update(_record_query_timings(
            timer, ids, todo, totals, groups,
            [(c[0], c[1], c[2], c[3]) for c in fetched["calls"]], fetched["index_s"]))

    with timer.stage("records", n_materials=len(new_records)) as t:
        # unchanged materials: only n_entries can have changed
        n_updated = 0
        for m in sorted(set(stored) & unchanged):
            total = max(int(totals.get(m, 0)), stored[m]["n_entries_sampled"])
            if stored[m]["n_entries"] != total:
                new_records[m] = dict(stored[m], n_entries=total,
                                      source_n_entries_at_augment=total)
                n_updated += 1
        root.records.put_many((new_records[m] for m in sorted(new_records)),
                              generation=new_generation(), tag=new_tag())
        t.update(n_written=len(new_records), n_n_entries_updated=n_updated,
                 symmetry_cpu_s=round(seconds["symmetry"], 3),
                 structures_cpu_s=round(seconds["structures"], 3),
                 matid_cpu_s=round(seconds["matid"], 3))

    all_records = {**{m: stored[m] for m in set(stored) & unchanged}, **new_records}
    no_usable = sorted(set(ids) - set(all_records))
    for m in no_usable:
        if m not in {f["material_id"] for f in failures
                     if f["stage"] in ("representative", "record", "compute")}:
            fail("material", "no entries in the index" if m not in sample
                 else "no usable entries", material_id=m)
    report = {"n_material_ids": len(ids), "n_materials": len(all_records),
              "n_unchanged": len(unchanged), "n_records_written": len(new_records),
              "n_entries_in_nomad": sum(totals.get(m, 0) for m in sample),
              "n_entries_sampled": sum(len(es) for es in sample.values()),
              "n_entries_fetched": len(entry_ids),
              "n_entries_used": (sum(len(es) for es in groups.values())
                                 + sum(len(stored[m]["source_entry_ids"])
                                       for m in set(stored) & unchanged)),
              "entries_not_used": dict(missing),
              "no_usable_entries": no_usable,
              "failures": failures,
              "symmetry_disagreements": fetched.get("symmetry_disagreements", []),
              "topology_order_unexpected": fetched.get("topology_order_unexpected", {})}
    if not all_records:
        return report

    # MBTR rows into the store: the workers' rows, the rest computed here
    # (unchanged materials whose row is missing)
    # all rows come from the workers; a material whose computation timed out
    # is left out (listed as a compute failure, retried in the next run)
    all_reps = {m: representative_from_record(r) for m, r in all_records.items()
                if m not in not_computed}
    with timer.stage("mbtr", n_representatives=len(all_reps)) as t:
        n_items = len(timer.items["mbtr"])
        with_vec, rejected, n_new = describe_all(
            all_reps, _Precomputed(calc, mbtr_rows), store, log=log, warn=warn,
            timer=timer, force=settings.force_recompute,
            seconds_of={k: v["seconds"] for k, v in mbtr_rows.items()})
        t.update(timer.counts["mbtr"],
                 compute_s=sum(r["duration_s"] for r in timer.items["mbtr"][n_items:]))
    for m, reason in sorted(rejected.items()):
        fail("mbtr", reason, material_id=m)
    report.update(n_mbtr_computed=n_new, n_without_mbtr=len(rejected),
                  mbtr_problems={m: str(r) for m, r in rejected.items()},
                  with_mbtr=sorted(with_vec), descriptor_hash=calc.hash,
                  feature_store=str(store.root),
                  seconds=round(time.perf_counter() - t0, 1))
    return report


def process_materials(client, material_ids: Iterable[str], root, settings=None, *,
                      work: Path | None = None, make_calc: Callable = EntryMBTR,
                      source: str = "", log=print, warn=None,
                      timer: PipelineTimer = None, min_interval_s: float = 0.0,
                      processes: int = 0, material_timeout_s: float | None = None
                      ) -> dict:
    """Step 1 of 3 (see layout.py): fetch_materials + compute_materials, per
    material, independent of all other materials, so any subset can run in
    parallel with any other.

    client    a MaterialsDataSource (local folder, API, NOMAD storage)
    root      layout.MaterialsRoot or a directory
    work      directory for the fetched-archive cache (FETCHED) and the
              MatID structures (STRUCTURES); default: a temporary one
    Returns the report (counts, problems, failures, ``descriptor_hash``)."""
    import tempfile

    if work is None:
        with tempfile.TemporaryDirectory(prefix="nomad-materials-") as tmp:
            return process_materials(client, material_ids, root, settings,
                                     work=Path(tmp), make_calc=make_calc,
                                     source=source, log=log, warn=warn, timer=timer,
                                     min_interval_s=min_interval_s, processes=processes,
                                     material_timeout_s=material_timeout_s)
    root, settings, timer = _prepare(root, settings, warn, timer)
    fetched = fetch_materials(client, material_ids, root, settings, work=work,
                              log=log, warn=warn, timer=timer,
                              min_interval_s=min_interval_s)
    return compute_materials(fetched, root, settings, work=work, make_calc=make_calc,
                             source=source, log=log, warn=warn, timer=timer,
                             processes=processes, material_timeout_s=material_timeout_s)


def run_pipeline(work: Path, client, material_ids: Iterable[str], *, query: dict = None,
                 max_per_material: int = 200, k: int = KNN_K, species: str = "all",
                 min_samples: int = 10, make_calc: Callable = EntryMBTR,
                 source: str = "",
                 log=print, warn=None, timer: PipelineTimer = None,
                 force_recompute: bool = False, store_dir: Path = None):
    """process_materials + compute_neighbours for ``material_ids`` in one
    call, with the result as one row per material (rows.py). Kept for
    scripts and tests; the action uses the three
    functions directly. ``store_dir``: the root (default ``work``).
    Returns (rows, metadata, report)."""
    from .layout import MaterialsRoot, MaterialsSettings
    from .neighbours import compute_neighbours
    from .rows import record_rows

    settings = MaterialsSettings(max_per_material=max_per_material, query=query or {},
                                 min_samples=min_samples, species=species, k=k,
                                 force_recompute=force_recompute)
    root = MaterialsRoot(store_dir or work)
    report = process_materials(client, material_ids, root, settings, work=Path(work),
                               make_calc=make_calc, source=source, log=log, warn=warn,
                               timer=timer)
    if not report["n_materials"]:
        return [], None, report
    nb_report = compute_neighbours(root, settings, query_ids=report["with_mbtr"],
                                   make_calc=make_calc, log=log, timer=timer)
    records = root.records.get_many(set(material_ids))
    neighbours = root.neighbours(report["descriptor_hash"]).get_many(records)
    others = {m for n in neighbours.values() for m, _, _ in n["neighbours"]}
    rows = record_rows(records, neighbours,
                       root.records.get_many(others - set(records)))
    report.update(n_with_neighbours=sum(1 for n in neighbours.values()
                                        if n["neighbours"]),
                  n_materials_in_store=nb_report["n_pool"])
    return rows, {"knn": root.knn_meta(report["descriptor_hash"])}, report
