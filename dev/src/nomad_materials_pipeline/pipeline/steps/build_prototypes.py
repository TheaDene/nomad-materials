from __future__ import annotations

from dataclasses import dataclass

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.paths import GlobalPaths, MaterialPaths
from nomad_materials_pipeline.util import iter_jsonl, mkdir, write_json


@dataclass(frozen=True)
class Step3BuildPrototypes:
    name: str = "step3_build_prototypes"

    def run_for_material(self, cfg: PipelineConfig, g: GlobalPaths, mp: MaterialPaths, logger) -> None:
        out = mp.representative_path
        if cfg.skip_existing and out.exists():
            return

        if not mp.prepped_path.exists():
            raise FileNotFoundError(f"Step3: missing input prepped: {mp.prepped_path}")

        mkdir(out.parent)

        recs = list(iter_jsonl(mp.prepped_path))
        if not recs:
            raise RuntimeError(f"Step3: no records in {mp.prepped_path}")  # noqa: TRY003

        rep = None
        try:
            from nomad_materials_pipeline.pipeline.algorithms.prototype_cluster_select import summarize_material

            summary = summarize_material(
                material_id=mp.material_id,
                records=recs,
                max_prototypes=cfg.max_prototypes,
            )
            rep = summary.get("representative")

            if rep:
                logger.info("Step3: selected representative via clustering for %s", mp.material_id)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Step3: clustering selection failed for %s; falling back to first record. Error: %s",
                mp.material_id,
                str(e),
            )

        # Fallback: preserve previous behavior if clustering yields None
        if not rep:
            rep = recs[0]

        write_json(out, rep)