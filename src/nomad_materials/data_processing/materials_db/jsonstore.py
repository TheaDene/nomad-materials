"""
Append-only store of JSON records, sharded like store.FeatureStore: for
millions of records written by many workers at the same time, on a shared
file system (no file per record, no shared index to lock).

  <root>/shards/<generation>_<tag>-<part>.jsonl      one record per line
  <root>/shards/<generation>_<tag>-<part>.meta.json  written last: shard complete

Every record has a key (``key`` field, default "material_id"). A key can be
written again later; the newest record wins: higher generation, then later
shard name, then later line. A record {key: ..., "deleted": true} is a
tombstone. Each writer uses its own unique tag, so concurrent writers never
touch the same files; a writer that dies before the meta file is written
leaves nothing that counts.

The meta file holds the shard's smallest and largest key and the number of
records; with ``list_keys`` also all its keys (``stored_keys`` and
``shard_of`` then need no shard data). ``get_many`` only opens shards whose
key range can contain a wanted
key; after ``compact`` (sorted by key, ``records_per_shard`` each) that is
one shard per wanted key range.
"""
from __future__ import annotations

import bisect
import json
import os
import time
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path

DELETED = "deleted"


def new_generation() -> int:
    """Increasing integer for a write run (microseconds since the epoch)."""
    return time.time_ns() // 1000


def new_tag(prefix: str = "run") -> str:
    """Unique shard tag for one writer ('_' and '/' are not allowed)."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _jsonable(obj):
    """numpy scalars/arrays -> plain Python for json.dumps."""
    import numpy as np

    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def dumps(record: dict) -> str:
    return json.dumps(record, default=_jsonable, separators=(",", ":"))


class JsonShardStore:
    def __init__(self, root: os.PathLike, key: str = "material_id",
                 list_keys: bool = False):
        self.root = Path(root)
        self.shard_dir = self.root / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.key = key
        self.list_keys = list_keys

    # ------------------------------------------------------------------ #
    # writing
    # ------------------------------------------------------------------ #
    def writer(self, generation: int | None = None, tag: str | None = None,
               records_per_shard: int = 10_000) -> JsonShardWriter:
        return JsonShardWriter(self, new_generation() if generation is None
                               else int(generation), tag or new_tag(),
                               records_per_shard)

    def put_many(self, records: Iterable[dict], **kw) -> int:
        n = 0
        with self.writer(**kw) as w:
            for r in records:
                w.add(r)
                n += 1
        return n

    # ------------------------------------------------------------------ #
    # reading
    # ------------------------------------------------------------------ #
    def shards(self) -> list[tuple[str, dict]]:
        """Complete shards (meta present), oldest first: [(stem, meta)]."""
        out = []
        for p in self.shard_dir.glob("*.meta.json"):
            try:
                out.append((p.name[: -len(".meta.json")], json.loads(p.read_text())))
            except (OSError, ValueError):
                continue                     # removed by a concurrent compact
        return sorted(out, key=lambda sm: sm[0])

    def _lines(self, stem: str) -> Iterator[dict]:
        path = self.shard_dir / f"{stem}.jsonl"
        try:
            fh = open(path)
        except FileNotFoundError:
            return
        with fh:
            for raw in fh:
                if raw.strip():
                    yield json.loads(raw)

    def get_many(self, keys: Iterable[str], include_deleted: bool = False
                 ) -> dict[str, dict]:
        """Newest record per wanted key (tombstoned keys left out)."""
        wanted = sorted(set(keys))
        if not wanted:
            return {}
        want = set(wanted)
        out: dict[str, dict] = {}
        for stem, meta in self.shards():
            lo, hi = meta.get("min_key"), meta.get("max_key")
            if lo is None:
                continue
            i = bisect.bisect_left(wanted, lo)
            if i == len(wanted) or wanted[i] > hi:
                continue                     # no wanted key in [lo, hi]
            for rec in self._lines(stem):
                k = rec.get(self.key)
                if k in want:
                    out[k] = rec
        return {k: r for k, r in out.items() if include_deleted or not r.get(DELETED)}

    def get(self, key: str) -> dict | None:
        return self.get_many([key]).get(key)

    def latest(self) -> dict[str, dict]:
        """Newest record of every key (tombstoned keys left out). Reads all
        shards; for big stores prefer get_many or iter_latest after compact."""
        out: dict[str, dict] = {}
        for stem, _ in self.shards():
            for rec in self._lines(stem):
                out[rec[self.key]] = rec
        return {k: r for k, r in out.items() if not r.get(DELETED)}

    def keys(self) -> list[str]:
        return sorted(self.latest())

    def shard_of(self) -> dict[str, str]:
        """key -> stem of the newest shard holding it, from the meta files
        (stores written with list_keys)."""
        out: dict[str, str] = {}
        for stem, meta in self.shards():
            if "keys" not in meta:
                raise ValueError(f"shard {stem} does not list its keys")
            for k in meta["keys"]:
                out[k] = stem
        return out

    def stored_keys(self) -> set[str]:
        return set(self.shard_of())

    def read_shard(self, stem: str) -> dict[str, dict]:
        """key -> record of one shard (later lines win)."""
        return {rec[self.key]: rec for rec in self._lines(stem)}

    # ------------------------------------------------------------------ #
    def compact(self, generation: int | None = None,
                records_per_shard: int = 100_000, sort_key=None) -> list[str]:
        """Fold the newest record of every key into new shards sorted by
        key, or by ``sort_key(record)`` (tombstones dropped), and delete all
        older shards. Must not run while other processes write to the store."""
        old = [stem for stem, _ in self.shards()]
        latest = self.latest()
        order = (sorted(latest) if sort_key is None
                 else sorted(latest, key=lambda k: sort_key(latest[k])))
        with self.writer(generation, "compact", records_per_shard) as w:
            for k in order:
                w.add(latest[k])
        new = set(w.written)
        for stem in old:
            if stem not in new:
                (self.shard_dir / f"{stem}.meta.json").unlink(missing_ok=True)
                (self.shard_dir / f"{stem}.jsonl").unlink(missing_ok=True)
        return w.written


class JsonShardWriter:
    """Buffers records, writes a shard every ``records_per_shard`` records and
    on close. An exception inside the ``with`` block discards the unwritten
    buffer instead of writing a partial shard."""

    def __init__(self, store: JsonShardStore, generation: int, tag: str,
                 records_per_shard: int):
        if "_" in tag or "/" in tag:
            raise ValueError("tag must not contain '_' or '/'")
        self.store, self.generation, self.tag = store, generation, tag
        self.records_per_shard = max(1, int(records_per_shard))
        self._lines: list[str] = []
        self._keys: list[str] = []
        self._part = 0
        self.written: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.flush()
        return False

    def add(self, record: dict):
        k = record.get(self.store.key)
        if not isinstance(k, str) or not k:
            raise ValueError(f"record without a '{self.store.key}' string")
        self._lines.append(dumps(record))
        self._keys.append(k)
        if len(self._lines) >= self.records_per_shard:
            self.flush()

    def delete(self, key: str):
        self.add({self.store.key: key, DELETED: True})

    def flush(self):
        if not self._lines:
            return
        stem = f"{self.generation:020d}_{self.tag}-{self._part:04d}"
        d = self.store.shard_dir
        data, meta_path = d / f"{stem}.jsonl", d / f"{stem}.meta.json"
        tmp_data, tmp_meta = d / f".{stem}.jsonl.tmp", d / f".{stem}.meta.tmp"
        tmp_data.write_text("\n".join(self._lines) + "\n")
        meta = {"generation": self.generation, "n_records": len(self._lines),
                "key": self.store.key, "min_key": min(self._keys),
                "max_key": max(self._keys)}
        if self.store.list_keys:
            meta["keys"] = self._keys
        tmp_meta.write_text(json.dumps(meta))
        os.replace(tmp_data, data)
        os.replace(tmp_meta, meta_path)      # meta last: the shard now counts
        self.written.append(stem)
        self._lines, self._keys = [], []
        self._part += 1
