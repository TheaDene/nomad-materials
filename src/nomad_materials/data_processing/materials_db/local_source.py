"""
Archive data from a local folder instead of the NOMAD API.

The folder is written by download.py (the only code that uses the network):

  <data_dir>/
    manifest.json                 how and when it was downloaded (API, NOMAD
                                  version, query, material_ids,
                                  max_per_material, required, counts)
    index.jsonl                   the COMPLETE search index of the materials:
                                  {"entry_id", "material_id"} per entry
    archives/shards/...           jsonstore.JsonShardStore keyed by entry_id
                                  (one API hit per record: {"entry_id",
                                  "material_id", "archive"}), for the sampled
                                  entries only; a few thousand entries per
                                  shard file, no file per material

Format version 1 (archives/<material_id>.jsonl, one file per material) is
converted by download.py on its next run.

Archives hold only the quantities the pipeline reads (DOWNLOAD_REQUIRED, the
union of the three request templates), nested under their full archive paths
exactly as the API returns them for a ``required`` query. ``prune`` cuts a
stored archive down to one template, so every fetch_* method returns what the
API would return for the same request.

The index is complete, the archives are a sample: n_entries per material
stays the number of entries in NOMAD, and the pipeline's sample (the N
smallest entry ids, pipeline.sample_index) picks exactly the downloaded
entries for the same max_per_material. An entry without an archive behaves
like one the API did not return.

``MaterialsDataSource`` is what process_materials needs from a data source; both
nomad_api.NomadClient and LocalArchiveSource provide it.
"""
from __future__ import annotations

import copy
import json
import os
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

from .material_ids import REPR_SYSTEM_REQUIRED
from .nomad_data import ARCHIVE_REQUIRED, SYSTEM_REQUIRED

MATERIAL_ID_KEY = "results.material.material_id"
MANIFEST, INDEX, ARCHIVES = "manifest.json", "index.jsonl", "archives"
FORMAT_VERSION = 2


def archive_store(data_dir: os.PathLike):
    from .jsonstore import JsonShardStore

    return JsonShardStore(Path(data_dir) / ARCHIVES, key="entry_id", list_keys=True)


@runtime_checkable
class MaterialsDataSource(Protocol):
    """What process_materials reads; hits are {"entry_id", "archive"} dicts."""

    def iter_index(self, query: dict) -> Iterable[tuple[str, str]]:
        """(entry_id, material_id) of every entry matching ``query``."""

    def fetch_archives(self, entry_ids: list[str]) -> list[dict]:
        """ARCHIVE_REQUIRED hits."""

    def fetch_systems(self, entry_ids: list[str]) -> list[dict]:
        """SYSTEM_REQUIRED hits."""

    def fetch_representative_systems(self, entry_ids: list[str]) -> list[dict]:
        """REPR_SYSTEM_REQUIRED hits."""


# --------------------------------------------------------------------------- #
# request templates
# --------------------------------------------------------------------------- #
def _split(key: str) -> tuple[str, int | None]:
    """'run[0]' -> ('run', 0); 'results' -> ('results', None)."""
    if key.endswith("]") and "[" in key:
        name, index = key[:-1].split("[", 1)
        return name, int(index)
    return key, None


def merge_required(*templates: dict) -> dict:
    """Union of ``required`` templates; '*' wins over a sub-template."""
    out: dict = {}
    for t in templates:
        for k, v in t.items():
            if v == "*" or out.get(k) == "*":
                out[k] = "*"
            elif isinstance(out.get(k), dict):
                out[k] = merge_required(out[k], v)
            else:
                out[k] = copy.deepcopy(v)
    return out


def prune(archive: dict, required: dict) -> dict:
    """The part of ``archive`` that ``required`` selects, as the API returns
    it: same nesting, '*' = everything below, 'name[i]' = a one-element list
    with item i, a sub-template applied to every item of a list. Missing
    sections are left out."""
    out = {}
    for key, spec in required.items():
        name, index = _split(key)
        if name not in archive:
            continue
        value = archive[name]
        if index is not None:
            # the index refers to the STORED list. Stored data was downloaded
            # with DOWNLOAD_REQUIRED ('run[0]'), so its run list holds only
            # NOMAD's run[0]: [0] is the only index that means the same here
            if not isinstance(value, list) or not -len(value) <= index < len(value):
                continue
            value = [value[index]]
        if spec == "*":
            out[name] = copy.deepcopy(value)
        elif isinstance(value, list):
            out[name] = [prune(v, spec) if isinstance(v, dict) else copy.deepcopy(v)
                         for v in value]
        elif isinstance(value, dict):
            out[name] = prune(value, spec)
        else:
            out[name] = copy.deepcopy(value)
    return out


# Everything the pipeline reads, in one template: what download.py fetches.
DOWNLOAD_REQUIRED = merge_required(ARCHIVE_REQUIRED, SYSTEM_REQUIRED,
                                   REPR_SYSTEM_REQUIRED)


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path) -> Iterator[dict]:
    """Lines of a jsonl file; a truncated last line (interrupted download)
    is skipped."""
    if not path.exists():
        return
    with open(path) as fh:
        for raw in fh:
            text = raw.strip()
            if not text:
                continue
            try:
                yield json.loads(text)
            except ValueError:
                continue


class LocalDataError(RuntimeError):
    pass


class LocalArchiveSource:
    """MaterialsDataSource over a folder written by download.py. No network.

    ``not_downloaded`` lists the material_ids of the last iter_index query
    that the folder does not contain (asked for, but never downloaded)."""

    n_requests = 0
    max_cached_shards = 8
    n_shard_reads = 0

    def __init__(self, data_dir: os.PathLike):
        self.root = Path(data_dir).expanduser()
        manifest = self.root / MANIFEST
        if not manifest.exists():
            raise LocalDataError(f"{self.root} is not a materials data folder "
                                 f"(no {MANIFEST}; create it with download.py)")
        self.manifest = json.loads(manifest.read_text())
        if int(self.manifest.get("format_version", 1)) < FORMAT_VERSION:
            raise LocalDataError(
                f"{self.root} has the old layout (one file per material); run "
                "download.py on it once to convert it (nothing is downloaded again)")
        self.material_ids = set(self.manifest.get("material_ids") or [])
        self._index: dict[str, list[str]] = {}          # material_id -> entry_ids
        self._material_of: dict[str, str] = {}
        for row in read_jsonl(self.root / INDEX):
            self._index.setdefault(row["material_id"], []).append(row["entry_id"])
            self._material_of[row["entry_id"]] = row["material_id"]
        self._store = archive_store(self.root)
        self._shard_of: dict[str, str] | None = None     # entry_id -> shard
        # the last few shards read (shard -> entry_id -> hit): download.py
        # writes the shards sorted by material, so a run over a range of
        # material_ids needs only the few shards of that range
        self._shards: OrderedDict[str, dict[str, dict]] = OrderedDict()
        self.not_downloaded: list[str] = []

    # -- index ---------------------------------------------------------------- #
    def iter_index(self, query: dict, **_) -> Iterator[tuple[str, str]]:
        """Entries of the material_ids in ``query``. Other filters cannot be
        evaluated locally: they must be the ones the data was downloaded
        with (manifest 'query'), else LocalDataError."""
        query = dict(query or {})
        ids = (query.pop(MATERIAL_ID_KEY, None) or {}).get("any")
        if ids is None:
            raise LocalDataError(
                f"local data can only be queried by {MATERIAL_ID_KEY}")
        downloaded_with = self.manifest.get("query") or {}
        if query != downloaded_with:
            raise LocalDataError(
                "the config asks for entries with "
                f"{json.dumps(query, sort_keys=True)}, "
                f"but {self.root} was downloaded with "
                f"{json.dumps(downloaded_with, sort_keys=True)}; download again with "
                "this query")
        self.not_downloaded = sorted(m for m in set(ids) if m not in self.material_ids)
        for mid in sorted(set(ids)):
            for eid in self._index.get(mid, ()):
                yield eid, mid

    # -- archives ------------------------------------------------------------- #
    def _hit(self, entry_id: str) -> dict | None:
        if self._shard_of is None:
            self._shard_of = self._store.shard_of()
        stem = self._shard_of.get(entry_id)
        if stem is None:
            return None
        if stem in self._shards:
            self._shards.move_to_end(stem)
        else:
            self._shards[stem] = self._store.read_shard(stem)
            self.n_shard_reads += 1
            while len(self._shards) > self.max_cached_shards:
                self._shards.popitem(last=False)
        return self._shards[stem].get(entry_id)

    def _fetch(self, entry_ids: Iterable[str], required: dict) -> list[dict]:
        out = []
        for eid in entry_ids:
            hit = self._hit(eid)
            if hit is not None:
                out.append({"entry_id": eid,
                            "archive": prune(hit["archive"], required)})
        return out

    def fetch_archives(self, entry_ids, *, required: dict | None = None, **_):
        return self._fetch(entry_ids, required or ARCHIVE_REQUIRED)

    def fetch_systems(self, entry_ids, **_):
        return self._fetch(entry_ids, SYSTEM_REQUIRED)

    def fetch_representative_systems(self, entry_ids, **_):
        return self._fetch(entry_ids, REPR_SYSTEM_REQUIRED)

    # -- provenance ----------------------------------------------------------- #
    @property
    def source(self) -> str:
        """For the entries' provenance: where the data originally came from."""
        return f"{self.manifest.get('api', '?')} (local copy {self.root}, " \
               f"downloaded {self.manifest.get('updated', '?')})"
