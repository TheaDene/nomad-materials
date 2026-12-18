"""The run directory of the materials action: everything a run knows lives
here, so any later activity, retry or action instance can continue it.
Plain Python (no Temporal), so it can be tested on its own.

    <runs>/<run_id>/
      config.json              run input + deployment options + config_hash,
                               the account that owns the upload, the action
                               working on the run; written LAST by
                               prepare_run (= prepared). Never the PAT
      upload.json              {"upload_id"}: the run's upload, created by
                               prepare_run
      resumes.json             only this file: the action with this id resumed
                               the run {"run_id"}
      chunks/<i>.json          material_ids of chunk i
      stale.json               neighbor lists invalidated by the pruning
      fetch/<i>/               fetch work directory of chunk i (fetched
                               archives, MatID structures);
      fetch/<i>/fetch.json     fetch result (= chunk i fetched)
      compute/<i>.json         compute report summary (= chunk i computed)
      with_record.json         the materials that will get an entry
      neighbors.json           neighbor report (= neighbors computed)
      graph_stats.json         graph statistics summary, or skipped
                               (= graph statistics computed)
      archives/<material_id>/<material_id>.archive.json
                               the files of the upload: one folder per
                               material, so NOMAD counts no other material's
                               file as part of an entry (its aux files, its
                               hash)
      entries/<i>.json         built entries of chunk i (= chunk i written)
      processing.json          processing of the upload requested / started /
                               finished
      failures/<stage>-<i>.jsonl   per activity; finalize_run merges them
      failures.jsonl           all failures of the run
      timing/<activity>.json   timing summary + per-item times per activity call
      result.json              the run's result (= finished)

Every file is written to ``.<name>.tmp`` and renamed, so a file that exists
is complete; a done marker is written after everything it marks.

Every run has its own upload and puts all its entries into it; it never
touches another one. Resuming a run continues in the same upload.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

from nomad_materials.data_processing.materials_db.layout import check_material_id

# deployment options that change what a run computes, or how it is cut into
# chunks: part of the config hash. Throttle, parallelism, timeouts and
# retries are not (a resumed run may use other values).
RESULT_OPTIONS = ("symmetry_engine", "knn_descriptor", "max_neighbors",
                  "store_knn_config", "entry_url", "source", "api", "data_dir",
                  "cache_dir", "k", "species", "chunk_size", "graph_stats")


class RunConfigError(Exception):
    """A run cannot be started or resumed as asked (never retried)."""


def write_json(path: Path, obj) -> Path:
    """``obj`` as JSON at ``path``, atomically (tmp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)
    return path


def read_json(path: Path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write_jsonl(path: Path, rows: Iterable[dict]) -> Path:
    """Rows as JSON lines at ``path``, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True, default=str) + "\n"
                           for r in rows))
    os.replace(tmp, path)
    return path


def config_hash(run_config: dict, options: dict) -> str:
    """Hash of the run's settings and the result-relevant options."""
    payload = json.dumps({"run": run_config,
                          "options": {k: options.get(k) for k in RESULT_OPTIONS}},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def mainfile(material_id: str) -> str:
    """Path of a material's archive in the run's upload (the entry's
    mainfile): alone in its own folder, see the module docstring."""
    return f"{material_id}/{material_id}.archive.json"


class RunDir:
    def __init__(self, runs_root: os.PathLike, run_id: str):
        self.run_id = run_id
        self.path = Path(runs_root) / run_id

    @classmethod
    def find(cls, runs_root: os.PathLike, run_id: str) -> RunDir:
        """The run ``run_id``, or the one the action with this id resumed."""
        resumed = read_json(Path(runs_root) / run_id / "resumes.json")
        return cls(runs_root, resumed["run_id"] if resumed else run_id)

    def resumed_by(self, run_id: str):
        """Note that the action with this id resumed the run, so that the run
        can be named by it, too."""
        if run_id != self.run_id:
            write_json(self.path.with_name(run_id) / "resumes.json",
                       {"run_id": self.run_id})

    # -- paths ---------------------------------------------------------------- #
    @property
    def config_file(self) -> Path:
        return self.path / "config.json"

    def chunk_file(self, i: int) -> Path:
        return self.path / "chunks" / f"{i}.json"

    def fetch_dir(self, i: int) -> Path:
        return self.path / "fetch" / str(i)

    def fetch_done(self, i: int) -> Path:
        return self.fetch_dir(i) / "fetch.json"

    def compute_done(self, i: int) -> Path:
        return self.path / "compute" / f"{i}.json"

    @property
    def neighbors_done(self) -> Path:
        return self.path / "neighbors.json"

    @property
    def graph_stats_done(self) -> Path:
        return self.path / "graph_stats.json"

    @property
    def stale_file(self) -> Path:
        return self.path / "stale.json"

    @property
    def upload_file(self) -> Path:
        return self.path / "upload.json"

    @property
    def archives_dir(self) -> Path:
        return self.path / "archives"

    def material_dir(self, material_id: str) -> Path:
        """The folder of one material's archive. It is deleted before it is
        written again, so an id that could lead out of archives/ (a run
        prepared before the input was checked) is refused."""
        try:
            return self.archives_dir / check_material_id(material_id)
        except ValueError as exc:
            raise RunConfigError(f"run {self.run_id}: {exc}") from exc

    @property
    def with_record_file(self) -> Path:
        return self.path / "with_record.json"

    def entries_done(self, i: int) -> Path:
        return self.path / "entries" / f"{i}.json"

    @property
    def processing_file(self) -> Path:
        return self.path / "processing.json"

    def failures_file(self, stage: str, i: int | None = None) -> Path:
        return self.path / "failures" / (f"{stage}-{i}.jsonl" if i is not None
                                         else f"{stage}.jsonl")

    @property
    def all_failures(self) -> Path:
        return self.path / "failures.jsonl"

    def timing_file(self, activity: str, i: int | None = None) -> Path:
        return self.path / "timing" / (f"{activity}-{i}.json" if i is not None
                                       else f"{activity}.json")

    @property
    def result_file(self) -> Path:
        return self.path / "result.json"

    # -- state ---------------------------------------------------------------- #
    @property
    def prepared(self) -> bool:
        return self.config_file.exists()

    def config(self) -> dict:
        cfg = read_json(self.config_file)
        if cfg is None:
            raise RunConfigError(f"run {self.run_id} is not prepared")
        return cfg

    @property
    def n_chunks(self) -> int:
        return int(self.config()["n_chunks"])

    def chunk(self, i: int) -> list[str]:
        ids = read_json(self.chunk_file(i))
        if ids is None:
            raise RunConfigError(f"run {self.run_id} has no chunk {i}")
        return ids

    @property
    def upload_id(self) -> str:
        info = read_json(self.upload_file)
        if info is None:
            raise RunConfigError(f"run {self.run_id} has no upload")
        return info["upload_id"]

    @property
    def account_id(self) -> str:
        """The account that owns the run's upload."""
        return self.config()["account_id"]

    def built(self) -> list[str]:
        """The materials whose entry is written, of all chunks."""
        return [m for i in range(self.n_chunks)
                for m in (read_json(self.entries_done(i)) or {}).get("built", [])]

    def reopen_processing(self):
        """Forget a failed processing of the upload, so that a resumed run
        sends the entries again."""
        processing = read_json(self.processing_file) or {}
        if processing.get("finished") and processing.get("failed"):
            for path in (self.result_file, self.all_failures,
                         self.failures_file("processing"), self.processing_file):
                path.unlink(missing_ok=True)

    def position(self) -> tuple[str, int]:
        """(phase, first chunk of that phase not done) from the done markers:
        where a resumed or continued run goes on."""
        n = self.n_chunks
        if self.result_file.exists():
            return "finalize", 0
        processing = read_json(self.processing_file) or {}
        if processing.get("finished"):
            return "finalize", 0
        if processing.get("started"):
            return "processing", 0
        if self.neighbors_done.exists():
            if not self.graph_stats_done.exists():
                return "graph_stats", 0
            todo = [i for i in range(n) if not self.entries_done(i).exists()]
            return ("entries", todo[0]) if todo else ("processing", 0)
        todo = [i for i in range(n) if not self.compute_done(i).exists()]
        return ("materials", todo[0]) if todo else ("neighbors", 0)
