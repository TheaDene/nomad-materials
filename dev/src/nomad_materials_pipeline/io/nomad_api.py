from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Sequence, Iterable

import requests


class NomadClient:
    def __init__(self, base_url: str, owner: str = "public", timeout: int = 60, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.owner = owner
        self.timeout = timeout
        self.retries = retries

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_exc: Exception | None = None

        for i in range(self.retries):
            try:
                r = requests.post(url, json=payload, timeout=self.timeout)
                # Give a useful error message on 422 (schema mismatch)
                if r.status_code == 422:
                    raise RuntimeError(
                        f"POST {url} returned 422. Response:\n{r.text}\nPayload:\n{payload}"
                    )
                r.raise_for_status()
                return r.json()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                # small backoff
                time.sleep(0.5 * (i + 1))

        raise RuntimeError(f"POST {url} failed after {self.retries} retries: {last_exc}")

    def next_entry_id_after(self, material_id: str, after: str | None) -> str | None:
        payload = {
            "query": {"results.material.material_id": material_id},
            "owner": self.owner,
            "required": {"include": ["entry_id"]},
            "pagination": {
                "page_size": 1,
                "order_by": "entry_id",
                "order": "asc",
            },
        }
        if after is not None:
            payload["pagination"]["page_after_value"] = after
        j = self._post("entries/query", payload)
        rows = j.get("data") or []
        if not rows:
            return None
        return rows[0].get("entry_id")


    def get_entry_ids_for_material(self, material_id: str, page_size: int = 200) -> list[str]:
        """
        Collect entry_ids for a given material_id via /entries/query (metadata-only).
        Mirrors stage1_two_step_fetch_material_structures.py step 1.【:contentReference[oaicite:3]{index=3}】
        """
        entry_ids: list[str] = []
        page = 1
        while True:
            payload = {
                "query": {"results.material.material_id": material_id},
                "owner": self.owner,
                "pagination": {"page_size": page_size, "page": page},
                "required": {"include": ["entry_id"]},
            }
            j = self._post("entries/query", payload)
            rows = j.get("data") or []
            if not rows:
                break
            for item in rows:
                eid = item.get("entry_id")
                if eid:
                    entry_ids.append(eid)
            page += 1
        return entry_ids

    def fetch_archive_for_entry(self, entry_id: str) -> dict | None:
        """
        Fetch the archive for a single entry_id via /entries/archive/query.
        Mirrors stage1_two_step_fetch_material_structures.py step 2.【:contentReference[oaicite:4]{index=4}】
        Returns the single object from response['data'][0] or None if not found.
        """
        payload = {
            "query": {"entry_id": entry_id},
            "owner": self.owner,
            "required": {
                # Keep broad like the stage1 script; can be narrowed later.
                "run": "*",
                "results": "*",
            },
            "pagination": {"page_size": 1},
        }
        j = self._post("entries/archive/query", payload)
        rows = j.get("data") or []
        if not rows:
            return None
        return rows[0]

    def _extract_final_system_from_archive(self, entry_obj: dict) -> dict | None:
        """
        Extract the final system (atoms/cell/pbc) from the archive response item.
        This is the critical “flattening” step from stage1_two_step_fetch_material_structures.py.【:contentReference[oaicite:5]{index=5}】
        Returns a flattened dict with top-level atoms_labels/atoms_positions/lattice_vectors/periodic.
        """
        try:
            entry_id = entry_obj.get("entry_id")
            archive = entry_obj.get("archive")
            if not isinstance(archive, dict) or not archive:
                return None

            run_list = archive.get("run")
            if not isinstance(run_list, list) or not run_list:
                return None

            # Optional extras from results (best-effort)
            results = archive.get("results") if isinstance(archive.get("results"), dict) else {}
            mat = (results.get("material") or {}) if isinstance(results, dict) else {}
            formula_reduced = mat.get("chemical_formula_reduced") or mat.get("chemical_formula_descriptive")

            # Prefer last run and last system
            for run in reversed(run_list):
                if not isinstance(run, dict):
                    continue
                systems = run.get("system")
                if not isinstance(systems, list) or not systems:
                    continue
                final_system = systems[-1]
                if not isinstance(final_system, dict):
                    continue
                atoms = final_system.get("atoms")
                if not isinstance(atoms, dict) or not atoms:
                    continue

                labels = atoms.get("labels")
                positions = atoms.get("positions")
                lattice_vectors = atoms.get("lattice_vectors")
                periodic = atoms.get("periodic")
                if labels is None or positions is None or lattice_vectors is None:
                    continue

                # Minimal sanity checks to avoid downstream failures
                if not isinstance(labels, list) or not isinstance(positions, list) or not isinstance(lattice_vectors, list):
                    continue
                if len(lattice_vectors) != 3:
                    continue

                return {
                    "entry_id": entry_id,
                    "atoms_labels": labels,
                    "atoms_positions": positions,
                    "lattice_vectors": lattice_vectors,
                    "periodic": periodic,
                    "n_atoms": len(labels),
                    "reduced_formula": formula_reduced,
                }

            return None
        except Exception:
            # Corrupt/unexpected entry shape -> skip entry
            return None

        

    def fetch_flat_structures_for_material(self, material_id: str, page_size: int = 200) -> list[dict]:
        """
        Bulk fetch (paged) via /entries/archive/query:
          - query by material_id
          - request archives in pages (many per HTTP call)
          - flatten final system to top-level structure keys

        Output is directly consumable by prep_structures_symmetry.py (expects lattice_vectors at top-level).【】
        """
        out: list[dict] = []
        # Archives are heavy; keep moderate default.
        default_page_size = 50
        cur_page_size = default_page_size

        # Cursor-based pagination state (NOMAD supports page_after_value/next_page_after_value)
        after: str | None = None

        # Failure handling
        failures_same_cursor = 0
        skipped_entries = 0
        fetched_pages = 0

        while True:
            payload = {
                "query": {"results.material.material_id": material_id},
                "owner": self.owner,
                "required": {
                    "run": {
                        "system": {
                            "atoms": {
                                "labels": "*",
                                "positions": "*",
                                "lattice_vectors": "*",
                                "periodic": "*",
                            }
                        }
                    },
                    "results": {
                        "material": {
                            "chemical_formula_reduced": "*"
                        }
                    }
                },
                "pagination": {
                    "page_size": cur_page_size,
                    "order_by": "entry_id",
                    "order": "asc",
                },
            }
            if after is not None:
                payload["pagination"]["page_after_value"] = after

            try:
                j = self._post("entries/archive/query", payload)
                failures_same_cursor = 0
            except RuntimeError:
                failures_same_cursor += 1

                # Escalation step 1: if we were using the default page size, try page_size=1
                # at the same cursor position. This helps isolate a single problematic archive.
                if failures_same_cursor == 3 and cur_page_size != 1:
                    cur_page_size = 1
                    # retry same cursor with smaller page size
                    continue

                # Escalation step 2: if even page_size=1 fails repeatedly at the same cursor,
                # skip the problematic entry_id by advancing the cursor using a cheap metadata query.
                if failures_same_cursor >= 6 and cur_page_size == 1:
                    nxt = self.next_entry_id_after(material_id, after)
                    if nxt is None:
                        break
                    after = nxt
                    skipped_entries += 1
                    failures_same_cursor = 0
                    cur_page_size = default_page_size
                    print(
                        f"material_id={material_id} SKIP entry_id={nxt} skipped={skipped_entries} out={len(out)}"
                    )
                    continue

                # Otherwise wait and retry the same request (same cursor, same page size)
                sleep_s = min(60, 2 ** min(failures_same_cursor, 6))
                time.sleep(sleep_s)
                continue  # retry same page
            
            rows = j.get("data") or []
            if not rows:
                break

            for entry_obj in rows:
                flat = self._extract_final_system_from_archive(entry_obj)
                if not flat:
                    continue
                flat["material_id"] = material_id
                out.append(flat)

            # Advance cursor
            pag = j.get("pagination") or {}
            nxt_after = pag.get("next_page_after_value")
            fetched_pages += 1

            print(
                f"material_id={material_id} pages={fetched_pages} page_size={cur_page_size} "
                f"out={len(out)} skipped={skipped_entries} after={nxt_after}"
            )

            if not nxt_after:
                break
            after = nxt_after

            # If we successfully got through a problematic region using page_size=1,
            # switch back to default for performance.
            if cur_page_size != default_page_size:
                cur_page_size = default_page_size
        return out


    def fetch_top_material_ids(
        self,
        n: int,
        elements: Optional[Sequence[str]] = None,
    ) -> list[str]:
        query: dict = {}
        if elements:
            # working script uses this colon syntax
            query["results.material.elements:all"] = list(elements)

        payload = {
            "query": query,
            "owner": self.owner,
            "aggregations": {
                "material_ids": {
                    "terms": {
                        "quantity": "results.material.material_id",
                        "size": n,
                    }
                }
            },
            # working script uses page_size=1 (some NOMAD versions dislike 0 here)
            "pagination": {"page_size": 1},
        }

        j = self._post("entries/query", payload)

        agg = (j.get("aggregations", {}) or {}).get("material_ids", {}) or {}
        terms = agg.get("terms", {}) or {}
        buckets = terms.get("data") or terms.get("buckets") or []

        # IMPORTANT: buckets use "value", not "key"
        material_ids = [b.get("value") for b in buckets if isinstance(b, dict) and b.get("value")]
        return material_ids[:n]


    def fetch_material_stats(self, material_id: str) -> Dict[str, Any]:
        payload = {
            "owner": self.owner,
            "query": {"results.material.material_id": material_id},
            "pagination": {"page_size": 1, "page_after_value": None},
            "required": {
                "include": [
                    "results.material.chemical_formula_reduced",
                    "results.material.chemical_formula_hill",
                ]
            },
            "aggregations": {
                "authors.name": {"terms": {"quantity": "authors.name", "size": 1000}},
                "upload_id": {"terms": {"quantity": "upload_id", "size": 1000}},
                "program_name": {"terms": {"quantity": "results.method.simulation.program_name", "size": 1000}},
            },
        }

        j = self._post("entries/query", payload)

        n_entries = int((j.get("pagination", {}) or {}).get("total", 0))

        aggs = j.get("aggregations", {}) or {}

        def n_unique(agg_name: str) -> int:
            terms = (aggs.get(agg_name, {}) or {}).get("terms", {}) or {}
            buckets = terms.get("data") or terms.get("buckets") or []
            # "data" buckets have {"value": ..., "count": ...}
            return len([b for b in buckets if isinstance(b, dict) and b.get("count", 0) > 0])

        # formulas from the one returned entry (optional)
        formula_reduced = None
        formula_hill = None
        rows = j.get("data") or []
        if rows:
            mat = (rows[0].get("results") or {}).get("material", {}) or {}
            formula_reduced = mat.get("chemical_formula_reduced")
            formula_hill = mat.get("chemical_formula_hill")

        return {
            "material_id": material_id,
            "n_entries": n_entries,
            "n_unique_authors": n_unique("authors.name"),
            "n_unique_uploads": n_unique("upload_id"),
            "n_unique_codes": n_unique("program_name"),
            "formula_reduced": formula_reduced,
            "formula_hill": formula_hill,
        }

    def fetch_structures_for_material(self, material_id: str, page_size: int = 200) -> List[dict]:
        payload = {
            "owner": self.owner,
            "query": {"results.material.material_id": material_id},
            "pagination": {"page_size": page_size, "order_by": "upload_create_time", "order": "desc"},
            # "required": {
            # "include": [
            #     "entry_id",
            #     "results.material.material_id",
            #     "results.material.chemical_formula_reduced",
            #     "results.material.chemical_formula_descriptive",
            #     "results.properties.structural",
            #     "results.method.simulation",
            #     "results.material.structural_type",
            #     "results.material.symmetry",
            # ]
            # },
        }
        j = self._post("entries/query", payload)
        return j.get("data") or []

