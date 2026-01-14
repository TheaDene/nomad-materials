# NOMAD Materials Pipeline

A small, linear analysis pipeline that selects “interesting” NOMAD `material_id`s,
fetches representative structures, optionally prepares and symmetry-filters them,
selects representatives (“prototypes”), and finally writes per-material
`.archive.json` files for downstream use (e.g. ingestion by the
**nomad-materials** plugin).

The pipeline is intentionally simple and readable. It is meant to be run as a
plain Python script (`run.py`) without any packaging or installation ceremony.

---

## Quickstart

### Requirements

- Python ≥ 3.9 (tested with 3.10–3.12)
- Internet access to the NOMAD API

### Setup

Create a virtual environment and install runtime dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install requests pandas tqdm
```

No `pip install -e .` or packaging step is required.

---

## Running the pipeline

The main entrypoint is **`run.py`** in the repository root.

Run all steps:

```bash
python run.py \
  --workdir analysis_runs/demo \
  --steps 0,1,2,3,4
```

Run only a subset of steps:

```bash
# Only rank and select material IDs
python run.py --workdir analysis_runs/demo --steps 0

# Only rebuild archives (requires existing representatives)
python run.py --workdir analysis_runs/demo --steps 4
```

Recompute outputs even if files already exist:

```bash
python run.py \
  --workdir analysis_runs/demo \
  --steps 0,1,2,3,4 \
  --no-skip-existing
```

---

## Output directory layout

All outputs are written under `--workdir`:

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

### Important files

- **`ranked_materials.csv`**  
  All ranked candidates with statistics and score.

- **`selected_material_ids.json`**  
  Final list of material IDs that pass thresholds and are processed further.

- **`<material_id>.archive.json`**  
  Final per-material archive file used downstream.

---

## Pipeline steps

### Step 0 — Rank and select materials
**Code:** `pipeline/steps/rank_materials.py`

- Fetches top material IDs from NOMAD.
- Computes:
  - number of entries
  - unique authors
  - unique uploads
  - unique codes
- Applies thresholds and ranks materials by a simple log-scaled score.

Relevant options:
- `--top-material-ids`
- `--analyze-top`
- `--min-authors`
- `--min-uploads`
- `--min-codes`
- `--elements Si O ...` (optional element filter)

---

### Step 1 — Fetch structures
**Code:** `pipeline/steps/fetch_structures.py`

- Fetches entry documents for each material ID.
- Writes raw entry data as JSONL.

This step can:
- Call an existing legacy script (if configured), or
- Fall back to a minimal NOMAD API query.

Output:
- `01_structures/<material_id>.jsonl`

---

### Step 2 — Prepare / symmetry filtering
**Code:** `pipeline/steps/prep_symmetry.py`

- Prepares raw structures for clustering and selection.
- Typical tasks:
  - remove volume-per-atom outliers
  - drop very large structures
  - compute or normalize symmetry information

If no external prep script is configured, this step is a pass-through.

Output:
- `02_prepped/<material_id>.jsonl`

Relevant options:
- `--symmetry-tol`
- `--max-atoms`
- `--vpa-min`, `--vpa-max`
- `--max-vacuum-ratio`

---

### Step 3 — Build prototypes / representatives
**Code:** `pipeline/steps/build_prototypes.py`

- Selects a representative structure per material.
- Can call an existing prototype-selection script.
- Fallback behavior: uses the first prepared structure.

Output:
- `03_prototypes/representatives/<material_id>.json`

Relevant options:
- `--max-prototypes`
- `--drop-vpa-factor`

---

### Step 4 — Build archives
**Code:** `pipeline/steps/build_archives.py`

- Builds a single `.archive.json` per material.
- Prefers reduced chemical formula if available.
- Embeds pipeline parameters for traceability.

Output:
- `04_archives/<material_id>.archive.json`

---

## Logging

Logs are written to:

```
logs/pipeline.log
```

Warnings are emitted if individual NOMAD requests fail; the pipeline continues
with remaining materials.

---

## Development notes

- All NOMAD HTTP requests are isolated in:
  ```
  io/nomad_api.py
  ```
  If NOMAD endpoints or aggregation formats change, fix them there.

- Each pipeline step is self-contained and can be modified independently.

- The pipeline is designed to be read top-down:
  - start with `run.py`
  - then `pipeline/run.py`
  - then individual steps in `pipeline/steps/`

---

## License / attribution

Internal research code. Add license information here if needed.
