from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Sequence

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

