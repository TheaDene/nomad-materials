"""
One row per material, from its record and neighbour list: the input of
entries.EntryBuilder (via entries._struct) and of pipeline.run_pipeline.

  kvp   material_id, representative_entry_id and the record keys in
        RECORD_KVP; none may start with 'knn_'
  data  source_entry_ids: [str]
        knn: {'elem': {entry_ids, material_ids, similarity, same_element_set}}
plus, once per run, the kNN provenance (entries._knn_meta):
        {k, metric, built, species, mbtr_config, descriptors}
"""
from __future__ import annotations

DESCRIPTOR = "elem"


# kvp keys of a row that come straight from the material record
RECORD_KVP = ("representative_entry_id", "representative_mode", "n_entries",
              "source_n_entries_at_augment", "n_entries_sampled",
              "n_entries_clustered", "rep_mean_similarity", "dbscan_eps",
              "dbscan_scope")


def knn_blob(record: dict, neighbour_record: dict | None,
             info: dict) -> dict | None:
    """The row's data['knn'] from a neighbour list (neighbours store):
    {'elem': {material_ids, entry_ids, similarity, same_element_set}}.
    ``info``: material_id -> (representative entry_id, elements) of the
    neighbours. None without neighbours."""
    nb = (neighbour_record or {}).get("neighbours") or []
    nb = [n for n in nb if n[0] in info]
    if not nb:
        return None
    own = set(record["elements"])
    return {DESCRIPTOR: {
        "material_ids": [m for m, _, _ in nb],
        "entry_ids": [info[m][0] for m, _, _ in nb],
        "similarity": [round(float(c), 6) for _, _, c in nb],
        "same_element_set": [set(info[m][1]) == own for m, _, _ in nb],
    }}


def record_row(record: dict, neighbour_record: dict | None, info: dict) -> dict:
    """One row (module docstring) from a material record and its neighbours."""
    kvp = {"material_id": record["material_id"],
           **{k: record[k] for k in RECORD_KVP},
           "augmented_at": record["built_at"]}
    data = {"source_entry_ids": list(record["source_entry_ids"])}
    blob = knn_blob(record, neighbour_record, info)
    if blob:
        data["knn"] = blob
    s = record["structure"]
    return {"symbols": s["symbols"], "cell": s["cell"], "frac": s["frac"],
            "kvp": kvp, "data": data}


def record_rows(records: dict, neighbours: dict, other_records: dict) -> list[dict]:
    """Rows for ``records`` (material_id -> record); ``neighbours``: their
    neighbour records; ``other_records``: records of neighbours outside
    ``records``."""
    every = {**other_records, **records}
    info = {m: (r["representative_entry_id"], r["elements"]) for m, r in every.items()}
    return [record_row(records[m], neighbours.get(m), info) for m in sorted(records)]
