"""
Archive data from the NOMAD installation this code runs in (an Oasis, or the
NOMAD server for an Action), read directly: no HTTP, no local copy.

  iter_index        nomad.search.search on NOMAD's Elasticsearch index, with
                    the same query dict the API takes
  fetch_*           the entries' archives from their upload files
                    (UploadFiles.read_archive), cut to the request template
                    by nomad.archive.RequiredReader: the reader the API's
                    /entries/archive/query uses, so the hits look exactly
                    like API hits for the same ``required``

Needs NOMAD's infrastructure (Elasticsearch, MongoDB, the files). Inside
NOMAD (the Action worker) it is set up already; elsewhere
(a script) NomadInternalSource sets it up from nomad.yaml on first use.

Visibility: ``owner=None`` (default) sees every entry of the installation,
published or not, which is what a local Oasis and a server-side Action
want; the archives are then read as NOMAD's admin user. Any owner of the
API ('public', 'visible', 'user', ...) can be given instead, with
``user_id`` where the owner needs one.

The materials' own entries are never part of the index: neither those of
the former materials parser (EXCLUDED_PARSERS) nor any MaterialsEntry, whoever
wrote it (EXCLUDED_ENTRY_TYPES: the action's archive.json entries). Only the
calculations the materials are made of are.
"""
from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Iterable, Iterator

from .local_source import MATERIAL_ID_KEY
from .nomad_data import ARCHIVE_REQUIRED

# parser_name of the entries of the former materials parser (an installation
# may still have them)
EXCLUDED_PARSERS = frozenset({"nomad_materials.parsers:materials_parser_entry_point"})
# entry_type of every entry with a MaterialsEntry data section (the action's
# entries are parsed by NOMAD's archive.json parser, so parser_name does not
# tell them apart)
EXCLUDED_ENTRY_TYPES = frozenset({"MaterialsEntry"})

# Elasticsearch returns at most 10,000 hits per page
MAX_PAGE_SIZE = 10_000


def _ensure_infrastructure():
    from nomad import infrastructure

    if infrastructure.elastic_client is None:
        infrastructure.setup_elastic()
    if infrastructure.mongo_client is None:
        infrastructure.setup_mongo()


@contextlib.contextmanager
def _in_working_directory():
    """NOMAD's file storage paths may be relative (.volumes/fs/...): they
    mean config.fs.working_directory, where NOMAD's processing runs. The
    parsers do not (run_parser changes into the mainfile's folder), so the
    upload files are opened from there and the directory is restored."""
    from nomad.config import config

    cwd = os.getcwd()
    target = config.fs.working_directory
    if not target or os.path.abspath(target) == cwd:
        yield
        return
    os.chdir(target)
    try:
        yield
    finally:
        os.chdir(cwd)


def _api_query(query: dict):
    """The API's query model for a query dict (what the API does with the
    request body; nomad.search.search does not convert plain dicts)."""
    from nomad.app.v1.models import WithQuery

    return WithQuery(query=query).query


class NomadInternalSource:
    """MaterialsDataSource on the NOMAD installation's own storage."""

    def __init__(self, owner: str | None = None, user_id: str | None = None,
                 page_size: int = 5000, excluded_parsers=EXCLUDED_PARSERS,
                 excluded_entry_types=EXCLUDED_ENTRY_TYPES):
        _ensure_infrastructure()
        self.owner, self.user_id = owner, user_id
        self.page_size = min(int(page_size), MAX_PAGE_SIZE)
        self.excluded_parsers = frozenset(excluded_parsers)
        self.excluded_entry_types = frozenset(excluded_entry_types)
        # same counters/hook as NomadClient, for the timing summary: one
        # "request" = one search page or one batch of archives read
        self.n_requests = 0
        self.on_request = None
        self._readers: dict[str, object] = {}

    # -- index ---------------------------------------------------------------- #
    def _search(self, query: dict, include: list[str], page_after=None,
                page_size=None):
        from nomad.app.v1.models import MetadataPagination, MetadataRequired
        from nomad.search import search

        self.n_requests += 1
        return search(
            owner=self.owner, user_id=self.user_id, query=_api_query(query),
            pagination=MetadataPagination(page_size=page_size or self.page_size,
                                          order_by="entry_id",
                                          page_after_value=page_after),
            required=MetadataRequired(include=include))

    def iter_index(self, query: dict, **_) -> Iterator[tuple[str, str]]:
        """(entry_id, material_id) of every matching entry, by entry_id."""
        include = ["entry_id", "parser_name", "entry_type", MATERIAL_ID_KEY]
        page_after, n_page = None, 0
        while True:
            t = time.perf_counter()
            page = self._search(query, include, page_after)
            self._report("entries/query", required="entries/query", query=query,
                         page_no=n_page, data=page.data, total=page.pagination.total,
                         seconds=time.perf_counter() - t)
            n_page += 1
            for hit in page.data:
                if (hit.get("parser_name") in self.excluded_parsers
                        or hit.get("entry_type") in self.excluded_entry_types):
                    continue
                mid = ((hit.get("results") or {}).get("material") or {}).get(
                    "material_id")
                if hit.get("entry_id") and mid:
                    yield hit["entry_id"], mid
            page_after = page.pagination.next_page_after_value
            if not page_after or not page.data:
                return

    # -- archives ------------------------------------------------------------- #
    def _uploads_of(self, entry_ids: list[str]) -> dict[str, str]:
        """entry_id -> upload_id, from the search index."""
        out: dict[str, str] = {}
        for i in range(0, len(entry_ids), MAX_PAGE_SIZE):
            chunk = entry_ids[i:i + MAX_PAGE_SIZE]
            page = self._search({"entry_id": {"any": chunk}},
                                ["entry_id", "upload_id"], page_size=len(chunk))
            out.update({h["entry_id"]: h["upload_id"] for h in page.data})
        return out

    def existing_entries(self, entry_ids: list[str]) -> set[str]:
        """The entry_ids that are in the search index (maintenance.
        orphaned_materials: materials whose entry was deleted)."""
        return set(self._uploads_of(list(entry_ids)))

    def _reader(self, required: dict):
        import json

        from nomad.archive import RequiredReader

        key = json.dumps(required, sort_keys=True)
        if key not in self._readers:
            self._readers[key] = RequiredReader(required, user=self._reader_user())
        return self._readers[key]

    def _reader_user(self):
        """The user RequiredReader reads as. It checks upload access when it
        resolves an archive's m_def, and refuses an unpublished upload to no
        user (401). With owner=None every entry is visible (module docstring),
        so the reader reads as NOMAD's admin user, who may view every upload;
        with an owner it reads as ``user_id`` (or no user)."""
        from nomad.config import config
        from nomad.datamodel import User

        if self.owner is None:
            return User(user_id=config.services.admin_user_id)
        return User(user_id=self.user_id) if self.user_id else None

    def fetch_archives(self, entry_ids: Iterable[str], *, required: dict | None = None,
                       label: str | None = None, **_) -> list[dict]:
        """{"entry_id", "archive"} hits, in the order of ``entry_ids``. An
        entry that is not in the index or has no archive file is left out
        (as the API leaves it out)."""
        required = required or ARCHIVE_REQUIRED
        entry_ids = list(dict.fromkeys(entry_ids))
        t = time.perf_counter()
        upload_of = self._uploads_of(entry_ids)
        reader = self._reader(required)
        by_eid = {}
        with _in_working_directory():
            self._read(entry_ids, upload_of, reader, by_eid)
        hits = [by_eid[e] for e in entry_ids if e in by_eid]
        self._report("entries/archive/query",
                     required=label or ("archive" if required is ARCHIVE_REQUIRED
                                        else "system"),
                     query={"entry_id": {"any": entry_ids}}, page_no=0, data=hits,
                     total=len(entry_ids), seconds=time.perf_counter() - t)
        return hits

    @staticmethod
    def _read(entry_ids, upload_of, reader, out: dict):
        """Upload by upload, each closed before the next is opened (a batch
        can span thousands of uploads: keeping them open would exhaust the
        file handles)."""
        from nomad.files import UploadFiles

        by_upload: dict[str, list[str]] = {}
        for eid in entry_ids:
            if upload_of.get(eid) is not None:
                by_upload.setdefault(upload_of[eid], []).append(eid)
        for uid, eids in by_upload.items():
            files = UploadFiles.get(uid)
            if files is None:                 # upload without files (deleted)
                continue
            try:
                for eid in eids:
                    try:
                        with files.read_archive(eid) as archive:
                            out[eid] = {"entry_id": eid,
                                        "archive": reader.read(archive, eid, uid)}
                    except KeyError:          # entry without archive (failed parse)
                        continue
            finally:
                files.close()

    # -- reporting / provenance ------------------------------------------------ #
    def _report(self, endpoint, *, required, query, page_no, data, total, seconds):
        if self.on_request is None:
            return
        mids = (query.get(MATERIAL_ID_KEY) or {}).get("any")
        eids = (query.get("entry_id") or {}).get("any")
        self.on_request(
            endpoint=endpoint, page=page_no, page_size=self.page_size,
            n_hits=len(data), total=total,
            n_material_ids=len(mids) if mids is not None else None,
            material_ids=mids if mids is not None and len(mids) <= 10 else None,  # noqa: PLR2004
            n_entry_ids=len(eids) if eids is not None else None,
            required=required, response_bytes=0, duration_s=seconds, attempts=1)

    @property
    def source(self) -> str:
        """For the entries' provenance."""
        try:
            from nomad.config import config

            api = config.api_url()
        except Exception:  # noqa: BLE001  (provenance only)
            api = "?"
        return f"{api} (read internally, owner={self.owner})"
