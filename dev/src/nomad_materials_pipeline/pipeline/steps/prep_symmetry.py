from __future__ import annotations

from dataclasses import dataclass

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.paths import GlobalPaths, MaterialPaths
from nomad_materials_pipeline.util import iter_jsonl, write_jsonl


@dataclass(frozen=True)
class Step2PrepSymmetry:
    name: str = "step2_prep_symmetry"

    def run_for_material(self, cfg: PipelineConfig, g: GlobalPaths, mp: MaterialPaths, logger) -> None:
        out = mp.prepped_path
        if cfg.skip_existing and out.exists():
            return

        if not mp.structures_path.exists():
            raise FileNotFoundError(f"Step2: missing input structures: {mp.structures_path}")

        # If optional deps are missing, fall back to pass-through.
        try:
            from nomad_materials_pipeline.pipeline.algorithms.prep_structures_symmetry import process

            process(
                in_path=mp.structures_path,
                out_path=out,
                tol=cfg.symmetry_tol,
                max_atoms=cfg.max_atoms,
                vpa_min=cfg.vpa_min,
                vpa_max=cfg.vpa_max,
                max_vacuum_ratio=cfg.max_vacuum_ratio,
            )

            logger.info("Step2: wrote prepped+symmetry JSONL: %s", str(out))
        except Exception as e:
            logger.warning(
                "Step2: prep_structures_symmetry unavailable; using pass-through for %s. Error: %s",
                mp.material_id,
                str(e),
            )
            write_jsonl(out, iter_jsonl(mp.structures_path))
