from __future__ import annotations

from dataclasses import dataclass

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.io.nomad_api import NomadClient
from nomad_materials_pipeline.paths import GlobalPaths, MaterialPaths
from nomad_materials_pipeline.util import import_module_from_repo_root, write_jsonl


@dataclass(frozen=True)
class Step1FetchStructures:
    name: str = "step1_fetch_structures"

    def run_for_material(self, cfg: PipelineConfig, g: GlobalPaths, mp: MaterialPaths, logger) -> None:
        out = mp.structures_path
        if cfg.skip_existing and out.exists():
            return

        # Prefer your existing script if present
        from pathlib import Path
        repo_root = Path.cwd()  # when running "python dev/run.py" from repo root

        try:
            mod = import_module_from_repo_root(repo_root, cfg.stage1_module)
            if hasattr(mod, "fetch_structures_for_material"):
                logger.info("Step1: using %s.fetch_structures_for_material for %s", cfg.stage1_module, mp.material_id)
                # Expect signature: (base_url, owner, material_id) -> list[dict] OR writes file
                res = mod.fetch_structures_for_material(cfg.base_url, cfg.owner, mp.material_id)
                if isinstance(res, list):
                    write_jsonl(out, res)
                elif res is None and out.exists():
                    pass
                else:
                    raise RuntimeError("stage1 module returned unexpected result")  # noqa: TRY003
                return
        except ModuleNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001
            logger.warning("Step1: stage1 module failed for %s, falling back to API: %s", mp.material_id, str(e))

        # Fallback: minimal API fetch
        client = NomadClient(base_url=cfg.base_url, owner=cfg.owner)
        data = client.fetch_structures_for_material(mp.material_id)
        write_jsonl(out, data)
