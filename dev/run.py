from __future__ import annotations

import sys
from pathlib import Path
import argparse

# -----------------------------------------------------------------------------
# Make local sources importable without pip install
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
SRC = REPO_ROOT / "src"
if SRC.exists():
    sys.path.insert(0, str(SRC))
else:
    sys.path.insert(0, str(REPO_ROOT))

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.pipeline.run import run_pipeline


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="NOMAD Materials analysis pipeline")

    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--base-url", default="https://nomad-lab.eu/prod/v1/api/v1")
    ap.add_argument("--owner", default="public")

    ap.add_argument("--top-material-ids", type=int, default=10_000)
    ap.add_argument("--analyze-top", type=int, default=100)

    ap.add_argument("--min-authors", type=int, default=3)
    ap.add_argument("--min-uploads", type=int, default=3)
    ap.add_argument("--min-codes", type=int, default=2)

    ap.add_argument("--symmetry-tol", type=float, default=0.1)
    ap.add_argument("--max-atoms", type=int, default=200)
    ap.add_argument("--vpa-min", type=float, default=1.0)
    ap.add_argument("--vpa-max", type=float, default=200.0)
    ap.add_argument("--max-vacuum-ratio", type=float, default=2.8)

    ap.add_argument("--max-prototypes", type=int, default=5)
    ap.add_argument("--drop-vpa-factor", type=float, default=2.5)

    ap.add_argument("--recompute-symmetry", action="store_true")
    ap.add_argument("--steps", default="0,1,2,3,4")
    ap.add_argument("--no-skip-existing", action="store_true")

    ap.add_argument("--elements", nargs="*", default=None)

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    steps = tuple(int(s) for s in args.steps.split(",") if s.strip())

    cfg = PipelineConfig(
        workdir=args.workdir,
        base_url=args.base_url,
        owner=args.owner,
        top_material_ids=args.top_material_ids,
        analyze_top=args.analyze_top,
        min_authors=args.min_authors,
        min_uploads=args.min_uploads,
        min_codes=args.min_codes,
        symmetry_tol=args.symmetry_tol,
        max_atoms=args.max_atoms,
        vpa_min=args.vpa_min,
        vpa_max=args.vpa_max,
        max_vacuum_ratio=args.max_vacuum_ratio,
        max_prototypes=args.max_prototypes,
        drop_vpa_factor=args.drop_vpa_factor,
        recompute_symmetry=args.recompute_symmetry,
        steps=steps,
        skip_existing=not args.no_skip_existing,
        elements=args.elements,
    )

    run_pipeline(cfg)


if __name__ == "__main__":
    main()
