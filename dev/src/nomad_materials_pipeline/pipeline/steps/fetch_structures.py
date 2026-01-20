from __future__ import annotations

from dataclasses import dataclass

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.io.nomad_api import NomadClient
from nomad_materials_pipeline.paths import GlobalPaths, MaterialPaths
from nomad_materials_pipeline.util import write_jsonl


@dataclass(frozen=True)
class Step1FetchStructures:
    name: str = "step1_fetch_structures"

    def run_for_material(self, cfg: PipelineConfig, g: GlobalPaths, mp: MaterialPaths, logger) -> None:
        out = mp.structures_path
        if cfg.skip_existing and out.exists():
            return

        # Always fetch via NOMAD API
        client = NomadClient(base_url=cfg.base_url, owner=cfg.owner)
        data = client.fetch_flat_structures_for_material(mp.material_id)
        write_jsonl(out, data)
        logger.info("Step1: wrote flattened structures JSONL: %s (n=%d)", str(out), len(data))
