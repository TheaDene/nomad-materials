"""
One row per material in the format of an "augmented" materials .db, i.e.
what parsers/_builder.read_structures returns for such a file. Both parsers
fill entries from this format with MaterialsParser._build_entry.

  kvp   material_id, representative_entry_id and the keys _builder reads
        (_AUG_TEXT_KEYS, _AUG_NUM_KEYS); none may start with 'knn_'
  data  source_entry_ids: [str]
        knn: {'elem': {entry_ids, material_ids, similarity, same_element_set}}
  meta  {'knn': {k, metric, built, species, mbtr_config, descriptors}}
"""
from __future__ import annotations

from typing import Optional

DESCRIPTOR = "elem"


def db_rows(reps: dict, neighbours: dict, rep_info: dict, totals: dict,
            built_at: str) -> list[dict]:
    """reps        material_id -> representative.Representative
    neighbours  material_id -> [(neighbour material_id, d2, cosine)]
    rep_info    material_id -> (representative entry_id, elements)
    totals      material_id -> number of entries of the material in NOMAD"""
    rows = []
    for mid in sorted(reps):
        rep = reps[mid]
        e, st = rep.entry, rep.stats
        total = max(int(totals.get(mid, 0)), rep.n_entries)
        kvp = {
            "material_id": mid,
            "representative_entry_id": rep.entry_id,
            "representative_mode": rep.mode,
            "n_entries": total,
            "source_n_entries_at_augment": total,
            "n_entries_sampled": rep.n_entries,
            "n_entries_clustered": int(st["n_entries_clustered"]),
            "rep_mean_similarity": float(st["rep_mean_similarity"]),
            "dbscan_eps": float(st["dbscan_eps"]),
            "dbscan_scope": str(st["dbscan_scope"]),
            "augmented_at": built_at,
        }
        data = {"source_entry_ids": list(rep.source_entry_ids)}
        nb = neighbours.get(mid)
        if nb:
            own = set(e["elements"])
            data["knn"] = {DESCRIPTOR: {
                "material_ids": [m for m, _, _ in nb],
                "entry_ids": [rep_info[m][0] for m, _, _ in nb],
                "similarity": [round(float(c), 6) for _, _, c in nb],
                "same_element_set": [set(rep_info[m][1]) == own for m, _, _ in nb],
            }}
        rows.append({"symbols": e["symbols"], "cell": e["cell"], "frac": e["frac"],
                     "kvp": kvp, "data": data})
    return rows


def knn_metadata(k: int, calc, built_at: str, provenance: Optional[dict] = None) -> dict:
    return {"knn": {"k": k, "metric": "cosine", "ranking": "euclidean",
                    "built": built_at, "descriptors": [DESCRIPTOR],
                    "species": list(calc.species), "mbtr_config": calc.mbtr_config,
                    **(provenance or {})}}
