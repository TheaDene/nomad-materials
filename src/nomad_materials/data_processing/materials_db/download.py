"""
Download the archive data of a set of materials into a local folder, for
LocalArchiveSource (local_source.py; layout described there). The only code
of the materials pipeline that needs the network when running locally.

    python -m nomad_materials.data_processing.materials_db.download \\
        alexandria.materials.json local_data/alexandria

The config file is a *.materials.json: material_ids, and optionally
max_per_material (default 200, as the parser; 0 = all entries), query and
api. ``--max-per-material`` overrides the file.

  1. index    every entry of these materials (entry_id, material_id) ->
              index.jsonl, complete (n_entries per material stays right).
              Materials already in index.jsonl keep their rows (a resumed
              download does not query the index again); --refresh-index
              queries all of them again, e.g. to pick up new NOMAD entries
  2. sample   the N smallest entry ids per material (pipeline.sample_index:
              the same entries the pipeline picks for max_per_material N)
  3. fetch    their archives with DOWNLOAD_REQUIRED, in batches, into the
              sharded archive store (local_source.py); entries already there
              are skipped, so an interrupted download continues where it
              stopped (losing at most the last unwritten shard)
  4. manifest manifest.json, rewritten after every run

Running it again with more material_ids adds them. The query and
max_per_material must stay the same for a folder (the local data would
otherwise mix two samples); use a new folder for different ones.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .local_source import (
    ARCHIVES,
    DOWNLOAD_REQUIRED,
    FORMAT_VERSION,
    INDEX,
    MANIFEST,
    MATERIAL_ID_KEY,
    archive_store,
    read_jsonl,
)
from .pipeline import sample_index

# a shard is written every ARCHIVES_PER_SHARD entries (and at the end)
ARCHIVES_PER_SHARD = 2000


class DownloadError(RuntimeError):
    pass


# when the API still answers 429 after the client's own retries: save what
# is there, wait this long and try again; after the last wait, stop (the
# next run continues where this one stopped)
RATE_LIMIT_WAITS_S = (300, 600, 1200, 1800, 1800, 1800)


def _by_material(record: dict) -> tuple[str, str]:
    return record["material_id"], record["entry_id"]


def _compacted(store) -> bool:
    """All shards come from one compaction (or there is at most one)."""
    stems = [stem for stem, _ in store.shards()]
    return len(stems) <= 1 or len({stem.split("_")[0] for stem in stems}) == 1 \
        and all("_compact-" in stem for stem in stems)


def _fetch_patiently(client, chunk, writer, waits_s, log, sleep):
    """client.fetch_archives(chunk), waiting out rate limits (429)."""
    from .nomad_api import RateLimitAPIError

    for n_waited in range(len(waits_s) + 1):
        try:
            return list(client.fetch_archives(chunk, required=DOWNLOAD_REQUIRED))
        except RateLimitAPIError:
            if n_waited == len(waits_s):
                raise
            writer.flush()
            log(f"  rate limited (429): waiting {waits_s[n_waited] / 60:.0f} min "
                f"({n_waited + 1}/{len(waits_s)})")
            sleep(waits_s[n_waited])


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_atomic(path: Path, text: str):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def convert_v1(out: Path, log=print) -> int:
    """Format 1 (archives/<material_id>.jsonl, one file per material) ->
    the sharded archive store. Returns the number of archives converted."""
    old_files = sorted((out / ARCHIVES).glob("*.jsonl"))
    if not old_files:
        return 0
    store = archive_store(out)
    have = store.stored_keys()
    n = 0
    with store.writer(records_per_shard=ARCHIVES_PER_SHARD) as w:
        for path in old_files:
            for hit in read_jsonl(path):
                if hit["entry_id"] not in have:
                    w.add({"entry_id": hit["entry_id"], "material_id": path.stem,
                           "archive": hit["archive"]})
                    n += 1
    for path in old_files:                # only after every shard is written
        path.unlink()
    log(f"converted {n} archives from {len(old_files)} per-material files to "
        f"{len(w.written)} shard(s)")
    return n


def _nomad_version(api: str) -> str | None:
    try:
        import requests
        return requests.get(api.rstrip("/") + "/info", timeout=30).json().get(
            "version")
    except Exception:  # noqa: BLE001  (provenance only)
        return None


def download(client, out: os.PathLike, material_ids, *, query: dict | None = None,  # noqa: PLR0912, PLR0915 - one step-by-step procedure
             max_per_material: int = 200, api: str = "", batch: int = 50,
             refresh_index: bool = False, pause_s: float = 0.0,
             rate_limit_waits_s=RATE_LIMIT_WAITS_S,
             log: Callable[[str], None] = print, sleep=time.sleep) -> dict:
    """Download into ``out``; returns the manifest. ``client`` is a
    nomad_api.NomadClient (or anything with iter_index and
    fetch_archives(ids, required=...))."""
    out = Path(out).expanduser()
    (out / ARCHIVES).mkdir(parents=True, exist_ok=True)
    convert_v1(out, log=log)
    store = archive_store(out)
    query = dict(query or {})
    query.pop(MATERIAL_ID_KEY, None)
    ids = sorted(set(material_ids))

    old = {}
    if (out / MANIFEST).exists():
        old = json.loads((out / MANIFEST).read_text())
        for key, value in (("query", query), ("max_per_material", max_per_material),
                           ("required", DOWNLOAD_REQUIRED)):
            if old.get(key) != value:
                raise DownloadError(
                    f"{out} was downloaded with {key}={json.dumps(old.get(key))}, this "
                    f"run asks for {json.dumps(value)}; use a new folder")
        if api and old.get("api") and old["api"] != api:
            raise DownloadError(f"{out} was downloaded from {old['api']}, not {api}")

    # 1. index: complete, for every requested material not indexed yet
    #    (all of them with refresh_index; their old rows are replaced)
    t0 = time.perf_counter()
    wanted = set(ids)
    index = list(read_jsonl(out / INDEX))
    indexed = {r["material_id"] for r in index}
    ask = sorted(wanted if refresh_index else wanted - indexed)
    if ask:
        new = sorted({(e, m) for e, m in client.iter_index(
            {**query, MATERIAL_ID_KEY: {"any": ask}}) if m in set(ask)})
        index = [r for r in index if r["material_id"] not in set(ask)]
        index += [{"entry_id": e, "material_id": m} for e, m in new]
        index.sort(key=lambda r: (r["material_id"], r["entry_id"]))
        _write_atomic(out / INDEX, "".join(json.dumps(r) + "\n" for r in index))
    rows = [(r["entry_id"], r["material_id"]) for r in index
            if r["material_id"] in wanted]
    log(f"index: {len(rows)} entries for {len({m for _, m in rows})}/{len(ids)} "
        f"material_ids, {len(ask)} queried ({time.perf_counter() - t0:.1f} s)")

    # 2. sample, 3. fetch what is not there yet
    sample, totals = sample_index(rows, max_per_material)
    have = store.stored_keys()
    todo = sorted((e, m) for m, es in sample.items() for e in es if e not in have)
    n_sampled = sum(len(es) for es in sample.values())
    log(f"sample: {n_sampled} entries (max_per_material={max_per_material}), "
        f"{n_sampled - len(todo)} already downloaded, {len(todo)} to fetch")
    material_of = dict(todo)
    missing: list[str] = []
    t0, n_bytes = time.perf_counter(), 0
    with store.writer(records_per_shard=ARCHIVES_PER_SHARD) as w:
        try:
            for i in range(0, len(todo), batch):
                chunk = [e for e, _ in todo[i:i + batch]]
                got = set()
                if pause_s and i:
                    sleep(pause_s)
                for hit in _fetch_patiently(client, chunk, w, rate_limit_waits_s,
                                            log, sleep):
                    eid = hit.get("entry_id")
                    if eid not in material_of or eid in got:
                        continue
                    archive = dict(hit.get("archive") or {})
                    archive.pop("m_ref_archives", None)
                    record = {"entry_id": eid, "material_id": material_of[eid],
                              "archive": archive}
                    w.add(record)
                    got.add(eid)
                    n_bytes += len(json.dumps(record)) + 1
                missing.extend(e for e in chunk if e not in got)
                done = min(i + batch, len(todo))
                if done == len(todo) or (i // batch) % 10 == 0:
                    log(f"  {done}/{len(todo)} fetched, {n_bytes / 1e6:.1f} MB "
                        f"({time.perf_counter() - t0:.0f} s)")
        except BaseException:
            # every record added is a complete archive: keep them, so the next
            # run only fetches the rest (the writer drops them on an exception)
            w.flush()
            raise
    if missing:
        log(f"{len(missing)} entries were not returned by the API (e.g. "
            f"{', '.join(missing[:3])}); they are tried again next run")

    # sorted by material: a process working on a range of material_ids
    # reads only the few shards of that range (LocalArchiveSource keeps only
    # a few shards in memory)
    if not _compacted(store):
        t0 = time.perf_counter()
        written = store.compact(records_per_shard=ARCHIVES_PER_SHARD,
                                sort_key=_by_material)
        log(f"sorted the archives into {len(written)} shard(s) by material_id "
            f"({time.perf_counter() - t0:.0f} s)")

    # 4. manifest
    all_ids = sorted(set(old.get("material_ids") or []) | wanted)
    n_archives = len(store.stored_keys())
    manifest = {
        "format_version": FORMAT_VERSION,
        "api": api or old.get("api", ""),
        "nomad_version": old.get("nomad_version")
        or (_nomad_version(api) if api else None),
        "created": old.get("created") or _now(),
        "updated": _now(),
        "query": query,
        "max_per_material": max_per_material,
        "required": DOWNLOAD_REQUIRED,
        "material_ids": all_ids,
        "n_material_ids": len(all_ids),
        "n_materials_found": len({r["material_id"] for r in index}),
        "n_entries_in_index": len(index),
        "n_archives": n_archives,
        "not_found": sorted(set(all_ids) - {r["material_id"] for r in index}),
        "n_missing_last_run": len(missing),
    }
    _write_atomic(out / MANIFEST, json.dumps(manifest, indent=1) + "\n")
    log(f"done: {n_archives} archives for {manifest['n_materials_found']} materials "
        f"in {out}" + (f"; {len(manifest['not_found'])} material_ids have no "
                       "entries" if manifest["not_found"] else ""))
    return manifest


def main(argv=None):
    from .nomad_api import CENTRAL_API, NomadClient

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", help="*.materials.json (material_ids, ...)")
    ap.add_argument("out", help="data folder (created if needed)")
    ap.add_argument("--max-per-material", type=int, default=None,
                    help="entries per material (default: the config's, else 200; "
                         "0 = all)")
    ap.add_argument("--api", default=None, help="NOMAD API (default: the config's, "
                                                "else central NOMAD)")
    ap.add_argument("--batch", type=int, default=50, help="archives per request")
    ap.add_argument("--pause", type=float, default=0.0,
                    help="seconds to wait between archive requests (be gentle "
                         "with the server on long downloads)")
    ap.add_argument("--refresh-index", action="store_true",
                    help="query the index of every material again (default: only "
                         "materials not in index.jsonl yet)")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    api = args.api or cfg.get("api") or CENTRAL_API
    mpm = (args.max_per_material if args.max_per_material is not None
           else int(cfg.get("max_per_material", 200)))
    try:
        download(NomadClient(api), args.out, cfg["material_ids"],
                 query=cfg.get("query"), max_per_material=mpm, api=api,
                 batch=args.batch, refresh_index=args.refresh_index,
                 pause_s=args.pause)
    except DownloadError as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
