"""
Settings and on-disk layout of the materials pipeline.

The pipeline is three functions (pipeline.process_materials,
neighbours.compute_neighbours, entries.build_entries) that only talk to each
other through files under one root directory (the entry point's ``cache_dir``;
in production a directory on the shared file system that every worker can
reach):

  <root>/
    records/              JsonShardStore, key material_id: one record per
                          material (representative, statistics, symmetry,
                          conventional cell), written by process_materials
    entries/<account>/    JsonShardStore, key material_id: entry_id of the
                          material's newest entry in NOMAD, for the links
                          between materials. One store per account that owns
                          uploads (a hash of its id): a link never goes to an
                          entry of another account, which may be private
    mbtr-<hash>/          everything that depends on the descriptor config
      store.json, shards/ FeatureStore: one MBTR row per material
      neighbours/         JsonShardStore, key material_id: neighbour list
      knn.json            how the neighbour lists were computed
      graph_stats/        JsonShardStore, key material_id: in-degree, mutual
                          neighbour, uniqueness (graph_stats.py; full run only)
      graph_stats.json    summary and the neighbour build they came from

All stores are append-only and sharded: many workers can write at the same
time, a record written later wins. ``<hash>`` is mbtr.config_hash (species
list, MBTR settings, descriptor version, dscribe version): a new descriptor
gets new MBTR rows and neighbour lists, while the records stay valid.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

from .jsonstore import JsonShardStore

# k of the nearest-neighbour lists: ONE value for every kNN-derived quantity
# (lists, mean similarity, in-degree, mutual neighbours, figures, app
# titles). The entry point option ``k`` defaults to it; a k in a
# *.materials.json is ignored.
KNN_K = 10

# a material_id names files and folders (of a run, of an upload), so it can
# never be a path: no separators, no dots
MATERIAL_ID_PATTERN = r"^[A-Za-z0-9_-]+$"
MATERIAL_ID_MAX_LENGTH = 128


def is_material_id(text: str) -> bool:
    return (len(text) <= MATERIAL_ID_MAX_LENGTH
            and re.fullmatch(MATERIAL_ID_PATTERN, text) is not None)


def check_material_id(material_id: str) -> str:
    """``material_id`` if it is one, else ValueError. For every place that
    makes a path from an id: the id may come from a file or a store written
    before the input was checked."""
    if not is_material_id(material_id):
        raise ValueError(f"not a material id: {material_id!r:.80}")
    return material_id


@dataclass(frozen=True)
class MaterialsSettings:
    """Everything that controls a run, with its defaults. RunOptions.settings
    fills it from the entry point options and a run's settings."""
    # which entries, how the representative is chosen
    max_per_material: int = 200          # entries per material (0 = all)
    query: dict = field(default_factory=dict)   # extra search filters
    min_samples: int = 10                # DBSCAN min_samples
    symmetry_engine: str = "auto"        # auto (MatID, else spglib) / matid / spglib
    # descriptor
    species: str = "all"                 # 'all' (118 elements) or a JSON file
    force_recompute: bool = False        # compute records and MBTRs again
    # kNN
    k: int = KNN_K
    knn_block_rows: int | None = None    # candidates per block
    knn_max_memory_gb: float | None = None   # or: blocks sized to this budget
    knn_query_batch: int = 10_000        # queries per sparse_dot_topn call
    knn_oversample: int = 0              # extra candidates at the pre-selection cut
    knn_threads: int | None = None       # None = all CPUs
    # entries
    knn_descriptor: str = "auto"         # descriptor the kNN scalars summarise
    max_neighbors: int = 0               # cap of the neighbour table (0 = all)
    store_knn_config: bool = True        # copy the descriptor config into entries
    ego_graph_two_hops: bool = False     # neighbours' neighbours in the figure

    @classmethod
    def from_dict(cls, d: dict | None) -> MaterialsSettings:
        """Known keys of ``d`` (unknown ones are ignored), with type coercion
        for values that come from JSON."""
        d = d or {}
        kw = {}
        for f in fields(cls):
            if f.name not in d or d[f.name] is None:
                continue
            v = d[f.name]
            if f.type in ("int", "int | None"):
                v = int(v)
            elif f.type in ("float | None",):
                v = float(v)
            elif f.type == "bool":
                v = bool(v)
            elif f.type == "dict":
                v = dict(v)
            kw[f.name] = v
        return cls(**kw)

    def threads(self) -> int:
        return self.knn_threads or os.cpu_count() or 1


class MaterialsRoot:
    """Paths and stores under one root directory (module docstring).
    ``account_id``: whose entries ``entries`` holds; None: a single-user
    script (runner.run_materials)."""

    def __init__(self, root: os.PathLike, account_id: str | None = None):
        self.root = Path(root).expanduser()
        self.account = (hashlib.sha256(account_id.encode()).hexdigest()[:16]
                        if account_id else "local")
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def records(self) -> JsonShardStore:
        return JsonShardStore(self.root / "records")

    @property
    def entries(self) -> JsonShardStore:
        return JsonShardStore(self.root / "entries" / self.account)

    def all_entries(self) -> list[JsonShardStore]:
        """The entries stores of all accounts."""
        return [JsonShardStore(p.parent)
                for p in sorted((self.root / "entries").glob("*/shards"))]

    def descriptor_dir(self, descriptor_hash: str) -> Path:
        return self.root / f"mbtr-{descriptor_hash}"

    def features(self, calc):
        """FeatureStore of ``calc`` (an EntryMBTR or a test fake)."""
        from .mbtr import DESCRIPTOR_VERSION, dscribe_version
        from .store import FeatureStore

        return FeatureStore(self.descriptor_dir(calc.hash), calc.hash, calc.n_features,
                            info={"species": calc.species,
                                  "mbtr_config": calc.mbtr_config,
                                  "descriptor_version": DESCRIPTOR_VERSION,
                                  "dscribe": dscribe_version()})

    def neighbours(self, descriptor_hash: str) -> JsonShardStore:
        return JsonShardStore(self.descriptor_dir(descriptor_hash) / "neighbours")

    def knn_meta_path(self, descriptor_hash: str) -> Path:
        return self.descriptor_dir(descriptor_hash) / "knn.json"

    def knn_meta(self, descriptor_hash: str) -> dict:
        p = self.knn_meta_path(descriptor_hash)
        return json.loads(p.read_text()) if p.exists() else {}

    def graph_stats(self, descriptor_hash: str) -> JsonShardStore:
        return JsonShardStore(self.descriptor_dir(descriptor_hash) / "graph_stats")

    def graph_stats_meta_path(self, descriptor_hash: str) -> Path:
        return self.descriptor_dir(descriptor_hash) / "graph_stats.json"

    def graph_stats_meta(self, descriptor_hash: str) -> dict:
        p = self.graph_stats_meta_path(descriptor_hash)
        return json.loads(p.read_text()) if p.exists() else {}
