from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class PipelineConfig:
    # IO
    workdir: Path

    # NOMAD API
    base_url: str = "https://nomad-lab.eu/prod/v1/api/v1"
    owner: str = "public"

    # Step 0: selection
    top_material_ids: int = 10_000
    analyze_top: int = 100
    min_authors: int = 3
    min_uploads: int = 3
    min_codes: int = 2
    elements: Optional[List[str]] = None

    # Structure prep / symmetry
    symmetry_tol: float = 0.1
    max_atoms: int = 200
    vpa_min: float = 1.0
    vpa_max: float = 200.0
    max_vacuum_ratio: float = 2.8

    # Prototypes
    max_prototypes: int = 5
    drop_vpa_factor: float = 2.5

    # Step 4
    recompute_symmetry: bool = False

    # Execution control
    steps: Sequence[int] = (0, 1, 2, 3, 4)
    skip_existing: bool = True

    # Optional: hook in your existing standalone scripts/modules if you want
    # (these are imported dynamically by step1/2/3 wrappers below)
    stage1_module: str = "stage1_two_step_fetch_material_structures"
    stage2_module: str = "prep_structures_symmetry"
    stage3_module: str = "prototype_cluster_select"
