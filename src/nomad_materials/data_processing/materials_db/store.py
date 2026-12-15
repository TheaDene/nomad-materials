"""
Append-only feature store: one MBTR row per material_id.

Why this shape
  * MBTR rows are computed one structure at a time by many workers. Each
    worker writes its OWN immutable shard files, so there is no shared index
    to lock (SQLite on a network volume is the thing to avoid here).
  * A material can be recomputed later (new representative, new entries).
    Nothing is rewritten in place: the newer shard simply wins. "Newer" is the
    ``generation`` (an increasing integer, e.g. the run start time in ns)
    and, inside one generation, the shard tag.
  * Removed materials get a tombstone record; rejected ones (MBTR filter) get
    a record with the reason, so process_materials does not retry them forever.
  * ``compact`` rewrites everything live into new shards sorted by
    material_id and drops the old ones.

Layout
  <root>/store.json                     config the rows were computed with
  <root>/shards/<g>_<tag>.features.npz  CSR, one row per "row" record
  <root>/shards/<g>_<tag>.meta.json     records; written last = shard complete

Writes go to temporary names first and are renamed into place (meta last),
exactly like save_chunk() in calc_mbtr_chunked.py: a worker killed mid-write
never leaves a shard that looks finished.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROW, REJECTED, DELETED = "row", "rejected", "deleted"


@dataclass
class Record:
    material_id: str
    kind: str                       # ROW | REJECTED | DELETED
    generation: int
    shard: str
    row: int = -1                   # row index inside the shard (ROW only)
    entry_id: str | None = None  # representative entry id
    fingerprint: str | None = None
    elements: list = field(default_factory=list)
    reason: str | None = None
    nnz: int | None = None       # non-zero values of the row (ROW only)


class StoreConfigError(RuntimeError):
    pass


class FeatureStore:
    def __init__(self, root: os.PathLike, config_hash: str, n_features: int,
                 info: dict | None = None):
        """Open the store at ``root``, creating it if needed.

        Refuses to open a store built with a different descriptor config:
        mixing rows from two configs would silently corrupt every distance.
        Start a new store (new root) for a new config.
        """
        self.root = Path(root)
        self.shard_dir = self.root / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.config_hash = config_hash
        self.n_features = int(n_features)
        cfg = self.root / "store.json"
        if cfg.exists():
            old = json.loads(cfg.read_text())
            if (old["config_hash"] != config_hash
                    or old["n_features"] != self.n_features):
                raise StoreConfigError(
                    f"{self.root} holds rows for config {old['config_hash']} "
                    f"({old['n_features']} features); this run uses {config_hash} "
                    f"({self.n_features}). Use a new store directory.")
        else:
            body = {"config_hash": config_hash, "n_features": self.n_features,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    **(info or {})}
            tmp = cfg.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(body, indent=1, sort_keys=True))
            os.replace(tmp, cfg)  # first writer wins; identical content anyway

    # ------------------------------------------------------------------ #
    # writing
    # ------------------------------------------------------------------ #
    def writer(self, generation: int, tag: str, flush_every: int = 500) -> ShardWriter:
        return ShardWriter(self, int(generation), tag, flush_every)

    # ------------------------------------------------------------------ #
    # reading
    # ------------------------------------------------------------------ #
    def _shards(self) -> list[str]:
        """Complete shards (meta present), oldest first."""
        stems = [p.name[: -len(".meta.json")]
                 for p in self.shard_dir.glob("*.meta.json")]
        return sorted(stems)  # zero-padded generation prefix -> time order

    def state(self) -> dict[str, Record]:
        """Latest record per material_id (tombstones included). Reads only the
        small meta files."""
        latest: dict[str, Record] = {}
        for stem in self._shards():
            meta = json.loads((self.shard_dir / f"{stem}.meta.json").read_text())
            if meta["config_hash"] != self.config_hash:
                raise StoreConfigError(f"shard {stem} has config {meta['config_hash']}")
            g = int(meta["generation"])
            for r in meta["records"]:
                rec = Record(material_id=r["material_id"], kind=r["kind"],
                             generation=g, shard=stem, row=r.get("row", -1),
                             entry_id=r.get("entry_id"),
                             fingerprint=r.get("fingerprint"),
                             elements=r.get("elements") or [],
                             reason=r.get("reason"), nnz=r.get("nnz"))
                prev = latest.get(rec.material_id)
                if prev is None or ((rec.generation, rec.shard)
                                    >= (prev.generation, prev.shard)):
                    latest[rec.material_id] = rec
        return latest

    def live(self, state: dict[str, Record] | None = None) -> dict[str, Record]:
        st = self.state() if state is None else state
        return {m: r for m, r in st.items() if r.kind == ROW}

    def load_matrix(self, material_ids: Iterable[str] | None = None,
                    state: dict[str, Record] | None = None):
        """CSR (n x n_features) of the live rows, in sorted material_id order
        (or in the given order). Returns (X, records). Each shard is opened
        once; peak RAM is the result plus one shard."""
        live = self.live(state)
        ids = sorted(live) if material_ids is None else list(material_ids)
        recs = [live[m] for m in ids]
        return self.load_records(recs), recs

    def load_records(self, recs: list[Record]) -> sp.csr_matrix:
        """Rows of the given ROW records, in the given order."""
        by_shard: dict[str, list[int]] = {}
        for i, r in enumerate(recs):
            by_shard.setdefault(r.shard, []).append(i)

        if any(r.kind != ROW for r in recs):
            raise ValueError("load_records: only ROW records have a vector")
        if not recs:
            return sp.csr_matrix((0, self.n_features), dtype=np.float32)
        blocks, order = [], []
        for stem, positions in by_shard.items():
            S = sp.load_npz(self.shard_dir / f"{stem}.features.npz").tocsr()
            blocks.append(S[[recs[i].row for i in positions]])
            order.extend(positions)
            del S
        X = sp.vstack(blocks, format="csr")
        # rows are in shard order; put them in the requested order
        inv = np.empty(len(order), dtype=np.int64)
        inv[np.asarray(order)] = np.arange(len(order))
        X = X[inv]
        X.sort_indices()
        return X

    def row_nnz(self, recs: list[Record]) -> list[int]:
        """Non-zero values per row; read from the shard files only for rows
        written before the store recorded them."""
        missing: dict[str, list[int]] = {}
        out = []
        for i, r in enumerate(recs):
            out.append(r.nnz)
            if r.nnz is None:
                missing.setdefault(r.shard, []).append(i)
        for stem, positions in missing.items():
            S = sp.load_npz(self.shard_dir / f"{stem}.features.npz").tocsr()
            counts = np.diff(S.indptr)
            for i in positions:
                out[i] = int(counts[recs[i].row])
        return out

    def plan_blocks(self, block_rows: int | None = None,
                    max_block_nnz: int | None = None,
                    state: dict[str, Record] | None = None) -> list[list[Record]]:
        """The live rows in sorted material_id order, cut into consecutive
        blocks of at most ``block_rows`` rows and/or ``max_block_nnz``
        non-zero values. Neither given: one block with everything."""
        recs = [r for _, r in sorted(self.live(state).items())]
        if not recs:
            return []
        if block_rows is None and max_block_nnz is None:
            return [recs]
        nnz = self.row_nnz(recs) if max_block_nnz is not None else None
        blocks, cur, cur_nnz = [], [], 0
        for i, r in enumerate(recs):
            n = nnz[i] if nnz is not None else 0
            full = ((block_rows is not None and len(cur) >= block_rows)
                    or (max_block_nnz is not None and cur
                        and cur_nnz + n > max_block_nnz))
            if full:
                blocks.append(cur)
                cur, cur_nnz = [], 0
            cur.append(r)
            cur_nnz += n
        blocks.append(cur)
        return blocks

    # ------------------------------------------------------------------ #
    def compact(self, generation: int, keep: Iterable[str] | None = None,
                rows_per_shard: int | None = None,
                blocks: list[list[str]] | None = None) -> str:
        """Fold all live rows and rejections into new shards, sorted by
        material_id, and delete every older shard. Tombstones are dropped:
        after compaction a removed material is simply absent. With ``keep``,
        only those materials survive (the cache is pruned to what the last
        run actually used). ``rows_per_shard`` = the kNN block size, or
        ``blocks`` = the kNN blocks themselves (lists of material_ids, as
        plan_blocks returns them): each block is then one shard and is read
        from one file. Neither: one shard (all rows in memory at once).

        ``generation`` must be newer than every existing shard, so the
        compacted records win if a crash leaves old shards behind. Old shards
        are removed only after the new ones are complete. Must not run while
        other processes write to the store."""
        st = self.state()
        if keep is not None:
            keep = set(keep)
            st = {m: r for m, r in st.items() if m in keep}
        old = self._shards()
        if blocks is not None:
            live = self.live(st)
            parts = [[live[m] for m in sorted(b) if m in live] for b in blocks]
            parts = [p for p in parts if p]
            covered = {r.material_id for p in parts for r in p}
            rest = [r for m, r in sorted(live.items()) if m not in covered]
            if rest:
                parts.append(rest)               # rows outside every block
        else:
            parts = self.plan_blocks(block_rows=rows_per_shard or 50_000, state=st)
        one_shard_per_part = blocks is not None or rows_per_shard is not None
        # part by part: peak memory is one output shard plus its sources
        with self.writer(generation, "compact", flush_every=10**12) as w:
            for part in parts:
                X = self.load_records(part)
                for i, r in enumerate(part):
                    w.add_row(r.material_id, X[i], entry_id=r.entry_id,
                              fingerprint=r.fingerprint, elements=r.elements)
                del X
                if one_shard_per_part:
                    w.flush()
            for r in st.values():
                if r.kind == REJECTED:
                    w.add_rejected(r.material_id, r.reason, entry_id=r.entry_id,
                                   fingerprint=r.fingerprint, elements=r.elements)
        new = set(w.written)
        for stem in old:
            if stem in new:
                continue
            # meta first: the shard stops counting
            for suffix in (".meta.json", ".features.npz"):
                (self.shard_dir / f"{stem}{suffix}").unlink(missing_ok=True)
        return ",".join(w.written)


class ShardWriter:
    """Buffers records and writes a shard every ``flush_every`` rows (and on
    close). Use as a context manager; an exception inside the block discards
    the unflushed buffer instead of writing a partial shard."""

    def __init__(self, store: FeatureStore, generation: int, tag: str,
                 flush_every: int):
        if "_" in tag or "/" in tag:
            raise ValueError("tag must not contain '_' or '/'")
        self.store, self.generation, self.tag = store, generation, tag
        self.flush_every = max(1, int(flush_every))
        self._rows: list[sp.csr_matrix] = []
        self._records: list[dict] = []
        self._part = 0
        self.written: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.flush()
        return False

    def add_row(self, material_id, row, *, entry_id=None, fingerprint=None,
                elements=()):
        row = sp.csr_matrix(row)
        if row.shape != (1, self.store.n_features):
            raise ValueError(
                f"row shape {row.shape}, expected (1, {self.store.n_features})")
        self._records.append({"material_id": material_id, "kind": ROW,
                              "row": len(self._rows), "entry_id": entry_id,
                              "fingerprint": fingerprint, "elements": list(elements),
                              "nnz": int(row.nnz)})
        self._rows.append(row)
        if len(self._rows) >= self.flush_every:
            self.flush()

    def add_rejected(self, material_id, reason, *, entry_id=None, fingerprint=None,
                     elements=()):
        self._records.append({"material_id": material_id, "kind": REJECTED,
                              "reason": reason, "entry_id": entry_id,
                              "fingerprint": fingerprint, "elements": list(elements)})

    def delete(self, material_id):
        self._records.append({"material_id": material_id, "kind": DELETED})

    def flush(self):
        if not self._records:
            return
        stem = f"{self.generation:020d}_{self.tag}-{self._part:04d}"
        d = self.store.shard_dir
        f, m = d / f"{stem}.features.npz", d / f"{stem}.meta.json"
        f_tmp, m_tmp = d / f"{stem}.tmp.npz", d / f"{stem}.meta.tmp"
        X = (sp.vstack(self._rows, format="csr") if self._rows
             else sp.csr_matrix((0, self.store.n_features), dtype=np.float32))
        sp.save_npz(f_tmp, X, compressed=False)
        m_tmp.write_text(json.dumps({"config_hash": self.store.config_hash,
                                     "generation": self.generation,
                                     "records": self._records}))
        os.replace(f_tmp, f)
        os.replace(m_tmp, m)   # meta last: the shard now counts
        self.written.append(stem)
        self._rows, self._records = [], []
        self._part += 1
