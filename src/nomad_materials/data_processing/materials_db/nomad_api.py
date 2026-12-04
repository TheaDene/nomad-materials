"""
Read-only client for the NOMAD search API (public data needs no token).

NOTE: request/response shapes follow the NOMAD v1 REST API docs
(https://docs.nomad-lab.eu/howto/manage/program/api.html) and could not be
tried from the environment this was written in. The first processing run
shows it; errors land in the processing log with the API's own message.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterator, Optional

from .nomad_data import ARCHIVE_REQUIRED

CENTRAL_API = "https://nomad-lab.eu/prod/v1/api/v1"

# search index page sizes tried in turn when a page fails (timeouts, 5xx):
# each page starts again at the first
INDEX_PAGE_LADDER = (5000, 1000, 200)

# answers that mean "busy or too slow right now", not "wrong request"
TRANSIENT_STATUS = {429, 502, 503, 504}
HTTP_INTERNAL_SERVER_ERROR = 500
HTTP_TOO_MANY_REQUESTS = 429


class TransientAPIError(RuntimeError):
    """NOMAD request failed in a way that may recover with a smaller request."""

    minimum_batch_size: int | None = None


class RateLimitAPIError(RuntimeError):
    """NOMAD kept rate-limiting (HTTP 429) beyond the client's total wait
    budget (``rate_limit_max_wait_s``). Retryable: the caller (download.py,
    a Temporal activity) waits longer and tries again."""


class ArchiveQueryDecodeError(TransientAPIError):
    """NOMAD could not decode an archive query; retry with fewer entries."""

    minimum_batch_size = 1


def _get_path(d: dict, dotted: str):
    for k in dotted.split("."):
        d = (d or {}).get(k)
    return d


def _retry_after(response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


class NomadClient:
    def __init__(self, api: str = CENTRAL_API, token: Optional[str] = None,
                 attempts: int = 5, backoff_s: float = 10.0,
                 rate_limit_max_wait_s: float = 300.0,
                 rate_limit_base_s: float = 5.0, rate_limit_max_sleep_s: float = 120.0):
        """``attempts``: tries per request for timeouts and 5xx. HTTP 429 is
        handled apart (as dev_phd/extend_dataset/nomad_fetch.py): wait for
        Retry-After, else rate_limit_base_s * 2^(n-1) up to
        rate_limit_max_sleep_s, and send the SAME request again; these waits
        do not count against ``attempts``. Once the waits of this client sum
        up to more than ``rate_limit_max_wait_s``, RateLimitAPIError.
        ``on_wait(seconds)`` is called before every 429 wait (heartbeats)."""
        import requests

        self.api = api.rstrip("/")
        self.s = requests.Session()
        if token:
            self.s.headers["Authorization"] = f"Bearer {token}"
        self.attempts, self.backoff_s = attempts, backoff_s
        self.rate_limit_max_wait_s = rate_limit_max_wait_s
        self.rate_limit_base_s = rate_limit_base_s
        self.rate_limit_max_sleep_s = rate_limit_max_sleep_s
        self.rate_limit_waited_s = 0.0           # total 429 waits of this client
        self.on_wait = None
        self._sleep = time.sleep
        # HTTP requests sent, retries included, by API path (for timing logs)
        self.n_requests = 0
        self.n_requests_by_path: dict[str, int] = {}
        # on_request(**fields) is called once per page of iter_index and
        # fetch_archives (fields: see _report); the parser sums them per
        # endpoint for the timing summary
        self.on_request = None
        self._last_bytes = 0

    def _post(self, path: str, body: dict, timeout: int = 300) -> dict:
        import requests

        url = f"{self.api}/{path}"
        last = ""
        last_status = None
        delay_s = 0.0
        attempt = n_rate_limited = 0
        while attempt < self.attempts:
            if delay_s:
                self._sleep(delay_s)
                delay_s = 0.0
            self.n_requests += 1
            self.n_requests_by_path[path] = self.n_requests_by_path.get(path, 0) + 1
            try:
                r = self.s.post(url, json=body, timeout=timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = f"{type(exc).__name__}: {exc}"
                last_status = None
                attempt += 1
                delay_s = self.backoff_s * attempt
                continue
            if r.status_code == HTTP_TOO_MANY_REQUESTS:
                # wait and send the same request again; not an attempt
                n_rate_limited += 1
                wait_s = _retry_after(r)
                if wait_s is None:
                    wait_s = min(self.rate_limit_base_s * 2 ** (n_rate_limited - 1),
                                 self.rate_limit_max_sleep_s)
                if self.rate_limit_waited_s + wait_s > self.rate_limit_max_wait_s:
                    raise RateLimitAPIError(
                        f"POST {url}: 429 Too Many Requests; waited "
                        f"{self.rate_limit_waited_s:.0f} s of at most "
                        f"{self.rate_limit_max_wait_s:.0f} s, next wait {wait_s:.0f} s; "
                        "retry later instead of reducing the archive batch")
                self.rate_limit_waited_s += wait_s
                if self.on_wait is not None:
                    self.on_wait(wait_s)
                delay_s = wait_s
                continue
            if r.status_code in TRANSIENT_STATUS:
                last = f"{r.status_code} {r.reason if hasattr(r, 'reason') else ''}".strip()
                last_status = r.status_code
                attempt += 1
                delay_s = self.backoff_s * attempt
                continue
            archive_decode_error = (
                r.status_code == HTTP_INTERNAL_SERVER_ERROR
                and path == "entries/archive/query"
            )
            if archive_decode_error:
                raise ArchiveQueryDecodeError(
                    f"POST {url} -> {r.status_code}: {r.text[:500]}")
            if r.status_code >= 400:
                raise RuntimeError(f"POST {url} -> {r.status_code}: {r.text[:500]}")
            self._last_bytes = len(getattr(r, "content", b"") or b"")
            return r.json()
        raise TransientAPIError(f"POST {url}: {last} ({self.attempts} attempts)"
                                + (f", last status {last_status}" if last_status else ""))

    def iter_index(self, query: dict, *, owner: str = "public",
                   page_sizes: tuple = INDEX_PAGE_LADDER) -> Iterator[tuple[str, str]]:
        """(entry_id, material_id) of every matching entry. Search index only
        (/entries/query): fast, no archives are read. A page that fails
        (TransientAPIError: timeouts, 5xx) is asked again with the next
        smaller page size of ``page_sizes``; every page starts at the
        largest. Rate limits are not a reason to shrink (RateLimitAPIError
        passes through)."""
        cursor, n_page = None, 0
        required = {"include": ["entry_id", "results.material.material_id"]}
        while True:
            for i, page_size in enumerate(page_sizes):
                pagination = {"page_size": page_size, "order_by": "entry_id",
                              "order": "asc"}
                if cursor:
                    pagination["page_after_value"] = cursor
                n0, t = self.n_requests, time.perf_counter()
                try:
                    page = self._post("entries/query", {
                        "owner": owner, "query": query, "pagination": pagination,
                        "required": required})
                    break
                except TransientAPIError:
                    if i == len(page_sizes) - 1:
                        raise
            self._report("entries/query", query, page, page_size, n_page, required,
                         time.perf_counter() - t, self.n_requests - n0)
            n_page += 1
            for hit in page.get("data", []):
                mid = _get_path(hit, "results.material.material_id")
                if hit.get("entry_id") and mid:
                    yield hit["entry_id"], mid
            cursor = (page.get("pagination") or {}).get("next_page_after_value")
            if not cursor or not page.get("data"):
                return

    def fetch_archives(self, entry_ids: list[str], *, owner: str = "public",
                       required: Optional[dict] = None,
                       label: str = None) -> list[dict]:
        """The archive sections the pipeline needs (nomad_data.ARCHIVE_REQUIRED:
        everything of an entry in one read: results.material with its topology), or
        ``required``, for the given entries, in one request."""
        hits, cursor, n_page = [], None, 0
        while True:          # follows pages in case the server caps page_size
            pagination = {"page_size": len(entry_ids)}
            if cursor:
                pagination["page_after_value"] = cursor
            query = {"entry_id": {"any": list(entry_ids)}}
            n0, t = self.n_requests, time.perf_counter()
            page = self._post("entries/archive/query", {
                "owner": owner, "query": query,
                "required": required or ARCHIVE_REQUIRED, "pagination": pagination},
                timeout=600)
            self._report("entries/archive/query", query, page, len(entry_ids), n_page,
                         label or ("other" if required else "archive"),
                         time.perf_counter() - t, self.n_requests - n0)
            n_page += 1
            hits += page.get("data", [])
            cursor = (page.get("pagination") or {}).get("next_page_after_value")
            if not cursor or not page.get("data") or len(hits) >= len(entry_ids):
                return hits

    def _report(self, endpoint, query, page, page_size, page_no, required, seconds,
                attempts):
        """One request (a page, retries included) -> on_request(**fields)."""
        if self.on_request is None:
            return
        mids = (query.get("results.material.material_id") or {}).get("any")
        eids = (query.get("entry_id") or {}).get("any")
        self.on_request(
            endpoint=endpoint, page=page_no, page_size=page_size,
            n_hits=len(page.get("data", [])),
            total=(page.get("pagination") or {}).get("total"),
            n_material_ids=len(mids) if mids is not None else None,
            material_ids=mids if mids is not None and len(mids) <= 10 else None,  # noqa: PLR2004
            n_entry_ids=len(eids) if eids is not None else None,
            required=required, response_bytes=self._last_bytes,
            duration_s=seconds, attempts=attempts)

    def fetch_representative_systems(self, entry_ids: list[str], *,
                                     owner: str = "public") -> list[dict]:
        """All run[0].system with their is_representative flag
        (material_ids.REPR_SYSTEM_REQUIRED), to recompute NOMAD's material_id."""
        from .material_ids import REPR_SYSTEM_REQUIRED
        return self.fetch_archives(entry_ids, owner=owner,
                                   required=REPR_SYSTEM_REQUIRED, label="repr-system")
