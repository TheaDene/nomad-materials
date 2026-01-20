# NOMAD Materials Pipeline

A small, linear analysis pipeline that selects **interesting** NOMAD `material_id`s,
fetches **all associated structures** robustly from the NOMAD API, prepares and
symmetry-filters them, selects **representative prototypes via clustering**, and
finally writes per-material `.archive.json` files for downstream use (e.g. ingestion
by the **nomad-materials** plugin).

The pipeline is intentionally simple and readable. It is meant to be run as a
plain Python script (`run.py`) without any packaging or installation ceremony.

---
## Repo Structure
```
nomad-materials/
└── dev/
    ├── README.md
    ├── run.py
    └── src/
        └── nomad_materials_pipeline/
            ├── __init__.py
            ├── config.py
            ├── logging.py
            ├── paths.py
            ├── util.py
            ├── io/
            │   ├── __init__.py
            │   └── nomad_api.py
            └── pipeline/
            │   ├── __init__.py
            │   ├── run.py
            │   ├── step_base.py
            │   └── steps/
            │       ├── __init__.py
            │       ├── rank_materials.py
            │       ├── fetch_structures.py
            │       ├── prep_symmetry.py
            │       ├── build_prototypes.py
            │       └── build_archives.py
            └── algorithms/
                ├── __init__.py
                ├── prototype_cluster_select.py
                └── prep_structures_symmetry.py

```

---

## Quickstart

### Requirements
- Python ≥ 3.9 (tested with 3.10–3.12)
- Internet access to the NOMAD API

### Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install requests pandas tqdm
```

No packaging or installation step is required.

---

## Running the pipeline

The main entrypoint is **`dev/run.py`**.

Run all steps:
```bash
python dev/run.py \
  --workdir analysis_runs/demo \
  --steps 0,1,2,3,4
```

Recompute outputs even if files already exist:
```bash
python dev/run.py \
  --workdir analysis_runs/demo \
  --steps 0,1,2,3,4 \
  --no-skip-existing
```

---

## Output directory layout
```
analysis_runs/demo/
  00_rank/
    ranked_materials.csv
    selected_material_ids.json
  01_structures/
    <material_id>.jsonl
  02_prepped/
    <material_id>.jsonl
  03_prototypes/
    representatives/
      <material_id>.json
  04_archives/
    <material_id>.archive.json
  logs/
    pipeline.log
```

---

## Pipeline steps

### Step 0 — Rank and select materials
**Code:** `pipeline/steps/rank_materials.py`

- Queries NOMAD for candidate `material_id`s.
- Computes statistics:
  - number of entries
  - unique authors
  - unique uploads
  - unique codes
- Applies thresholds and ranks materials using a simple log-scaled score.

Outputs:
- `ranked_materials.csv`
- `selected_material_ids.json`

---

### Step 1 — Fetch structures (robust, full fetch)
**Code:** `pipeline/steps/fetch_structures.py`  
**API logic:** `io/nomad_api.py`

- Fetches **all entry archives** for each `material_id` using the NOMAD
  `entries/archive/query` endpoint.
- Uses **cursor-based pagination** (`page_after_value`) to avoid deep paging issues.
- Automatically falls back to `page_size=1` if a bulk request fails.
- **Skips individual broken entries** if an archive repeatedly fails to load,
  while continuing with the rest of the material.

This step is designed to *never get stuck* on a single bad entry.

Output:
- `01_structures/<material_id>.jsonl` (flattened structures)

---

### Step 2 — Prepare structures & symmetry
**Code:** `pipeline/steps/prep_symmetry.py`

- Filters and prepares structures for comparison and clustering.
- Typical operations:
  - drop invalid geometries
  - filter by volume-per-atom range
  - filter by maximum atom count
  - compute symmetry (space group, crystal system, etc.)

Output:
- `02_prepped/<material_id>.jsonl`

---

### Step 3 — Build prototypes (clustering-based)
**Code:** `pipeline/steps/build_prototypes.py`

- Clusters prepared structures per material.
- Selects a **representative structure** from the dominant cluster.
- This replaces the earlier “take first structure” fallback.

Output:
- `03_prototypes/representatives/<material_id>.json`

---

### Step 4 — Build material archives
**Code:** `pipeline/steps/build_archives.py`

- Aggregates per-material information:
  - entry counts
  - author/upload/code statistics
  - representative entry ID
- Writes a single archive file per material.

Output:
- `04_archives/<material_id>.archive.json`

---

## Logging
Logs are written to:
```
analysis_runs/<workdir>/logs/pipeline.log
```

Warnings are emitted if individual NOMAD requests or entries fail; the pipeline
continues with remaining data.

---

## Design notes
- All NOMAD API interaction is isolated in `io/nomad_api.py`.
- The pipeline is intentionally linear and readable.
- Each step can be run independently if its inputs already exist.
- The code is optimized for **robustness over raw speed** when dealing with large
  and heterogeneous NOMAD datasets.

---

## License / attribution
Internal research code. Add license information here if needed.
