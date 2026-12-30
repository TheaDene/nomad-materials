"""The NOMAD upload of a run of the materials action, behind a small interface
so that the activities can be tested without NOMAD (tests use a fake with the
same methods).

Everything that changes an upload goes through NOMAD's HTTP API, with the
personal access token (PAT) given to the action: NOMAD then checks what the
account may do, and the account owns what is created. Reading (the state of
the upload, the PAT's permissions) uses NOMAD's own code.

Errors: RunConfigError for what a retry cannot fix (a refused PAT, a wrong
address, the upload limit), UploadAPIError for the rest (Temporal retries)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nomad_materials.actions.materials.run_state import RunConfigError

NEEDED_SCOPES = ("projects:read", "projects:write")
HTTP_OK = range(200, 300)
HTTP_REDIRECT = range(300, 400)
HTTP_REFUSED = (401, 403)
HTTP_NOT_FOUND = 404
HTTP_TRANSIENT = (408, 429, *range(500, 600))
# NOMAD's answers (status 400) while it is still working on the upload
BUSY = ("blocked by another process", "currently being processed")
# seconds to connect, and to wait for an answer
TIMEOUT = (10, 120)
UPLOAD_TIMEOUT = (10, 3600)         # NOMAD stores the whole file first


def _scope_name(scope: str) -> str:
    """``scope`` under its new name: NOMAD renamed uploads:* to projects:*."""
    resource, colon, action = scope.partition(":")
    return f"projects:{action}" if colon and resource == "uploads" else scope


class UploadAPIError(RuntimeError):
    """NOMAD's API cannot be reached or is busy: worth a retry."""


@dataclass
class UploadState:
    exists: bool
    main_author: str = ""
    published: bool = False
    processing: bool = False       # a process is running or waiting to run
    status: str = ""               # NOMAD's process_status
    n_entries: int = 0
    n_processed: int = 0
    n_failed: int = 0
    errors: tuple = ()
    complete_time: str = ""        # NOMAD's end of the last process (ISO, UTC)
    complete_epoch: float = 0.0    # the same, seconds since the epoch


class NomadUploads:
    """Uploads of this NOMAD installation. ``api_url``: its API, as the
    worker reaches it (.../api/v1)."""

    def __init__(self, api_url: str):
        self.api_url = api_url.rstrip("/")

    # -- reading (NOMAD's own code) -------------------------------------------- #
    def account(self, pat, min_hours: float = 0.0) -> str:
        """The user_id of the account ``pat`` belongs to. RunConfigError
        unless the PAT can do what a run needs, for ``min_hours`` from now."""
        from datetime import datetime, timedelta, timezone

        from nomad.auth.pat import pat_service

        record = pat_service.authenticate(pat.get_secret_value())
        if record is None:
            raise RunConfigError(
                "the personal access token (PAT) is not valid: this NOMAD "
                "installation did not issue it, or it has expired or was revoked")
        missing = sorted({_scope_name(s) for s in NEEDED_SCOPES}
                         - {_scope_name(s) for s in record.scopes})
        if missing:
            raise RunConfigError(
                f"the personal access token (PAT) lacks the scope(s) "
                f"{', '.join(missing)}: create a token that has them (older "
                f"NOMAD versions call projects:* scopes uploads:*)")
        until = record.expired_at
        if until is not None:
            if until.tzinfo is None:               # MongoDB's times are UTC
                until = until.replace(tzinfo=timezone.utc)
            if until < datetime.now(timezone.utc) + timedelta(hours=min_hours):
                raise RunConfigError(
                    f"the personal access token (PAT) expires at "
                    f"{until:%Y-%m-%d %H:%M} UTC, in less than {min_hours:g} hours: "
                    "a run can take long, create one that is valid for longer")
        return record.user_id

    def state(self, upload_id: str) -> UploadState:
        from nomad.processing import ProcessStatus, Upload

        upload = Upload.objects(upload_id=upload_id).first()
        if upload is None:
            return UploadState(exists=False)
        return UploadState(
            exists=True, main_author=str(upload.main_author),
            published=bool(upload.published), processing=upload.process_running,
            status=str(upload.process_status),
            n_entries=upload.total_entries_count,
            n_processed=upload.processed_entries_count,
            n_failed=upload.failed_entries_count,
            errors=tuple(upload.errors or ())
            if upload.process_status == ProcessStatus.FAILURE else (),
            complete_time=(upload.complete_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                           if upload.complete_time else ""),
            complete_epoch=_epoch(upload.complete_time))

    def failed_entries(self, upload_id: str) -> list[dict]:
        """Entries whose processing failed: {entry_id, mainfile, errors}."""
        from nomad.processing import Entry, ProcessStatus

        return [{"entry_id": e.entry_id, "mainfile": e.mainfile,
                 "errors": [str(x) for x in (e.errors or [])]}
                for e in Entry.objects(upload_id=upload_id,
                                       process_status=ProcessStatus.FAILURE)]

    # -- writing (HTTP API) ---------------------------------------------------- #
    def create(self, pat, account_id: str, name: str) -> str:
        """The id of the account's upload ``name``, created (empty) if there
        is none: a retry after a crash finds the one it had created."""
        found = self._request("GET", "uploads", pat, params={"upload_name": name})
        for upload in found.get("data") or []:
            # an upload somebody else shares with the account does not count
            if (upload.get("upload_name") == name
                    and upload.get("main_author") == account_id):
                return upload["upload_id"]
        return self._request("POST", "uploads", pat,
                             params={"upload_name": name})["upload_id"]

    def add_and_process(self, pat, upload_id: str, archive: Path) -> None:
        """Add the content of the zip file ``archive`` to the upload and start
        processing it (NOMAD goes on by itself; returns once it has the file)."""
        # asked first: a PAT refused in the middle of a big file would only
        # show as a broken connection
        self._request("GET", f"uploads/{upload_id}", pat)
        with open(archive, "rb") as f:
            self._request("PUT", f"uploads/{upload_id}/raw/", pat, data=f,
                          params={"file_name": "entries.zip"},
                          timeout=UPLOAD_TIMEOUT)

    def _request(self, method: str, path: str, pat, timeout=TIMEOUT, **kw) -> dict:
        import requests

        def bearer(request):
            # as auth: a header would lose against a ~/.netrc of the worker
            request.headers["Authorization"] = f"Bearer {pat.get_secret_value()}"
            return request

        url = f"{self.api_url}/{path}"
        what = f"{method} {url}"
        hint = "check the action's option nomad_api_url"
        try:
            # no redirects: the PAT goes to the configured address only
            r = requests.request(method, url, auth=bearer, timeout=timeout,
                                 allow_redirects=False,
                                 headers={"Accept": "application/json"}, **kw)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise UploadAPIError(
                f"{what}: {type(exc).__name__}; if this persists, {hint}") from exc
        except requests.RequestException as exc:       # not an address at all
            raise RunConfigError(f"{what}: {exc}; {hint}") from exc
        if r.status_code in HTTP_OK:
            try:
                return r.json()
            except ValueError:
                raise RunConfigError(
                    f"{what}: the answer is not from NOMAD's API; {hint}") from None
        answer = f"{what}: {r.status_code} {_detail(r)}"
        if r.status_code in HTTP_REFUSED:
            raise RunConfigError(
                "NOMAD refused the personal access token (PAT), it may have "
                "expired or been revoked: resume the run with a new one of the "
                f"same account ({answer})")
        if r.status_code in HTTP_TRANSIENT or any(b in answer for b in BUSY):
            raise UploadAPIError(answer)
        if r.status_code in HTTP_REDIRECT or r.status_code == HTTP_NOT_FOUND:
            raise RunConfigError(f"{answer}; {hint}")
        raise RunConfigError(answer)


def _detail(response) -> str:
    """NOMAD's error message of an answer."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return str(detail or response.reason or "")[:500]


def _epoch(moment) -> float:
    """A naive UTC datetime (MongoDB's) as seconds since the epoch."""
    from datetime import timezone

    if moment is None:
        return 0.0
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()
