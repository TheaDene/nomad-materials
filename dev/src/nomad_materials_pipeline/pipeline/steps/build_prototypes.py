from __future__ import annotations

from dataclasses import dataclass

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.paths import GlobalPaths, MaterialPaths
from nomad_materials_pipeline.util import import_module_from_repo_root, iter_jsonl, mkdir, write_json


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

        from pathlib import Path
        repo_root = Path.cwd()

        try:
            mod = import_module_from_repo_root(repo_root, cfg.stage3_module)
            if hasattr(mod, "select_representative"):
                logger.info("Step3: using %s.select_representative for %s", cfg.stage3_module, mp.material_id)
                rep = mod.select_representative(
                    in_path=str(mp.prepped_path),
                    max_prototypes=cfg.max_prototypes,
                    drop_vpa_factor=cfg.drop_vpa_factor,
                )
                if not isinstance(rep, dict):
                    raise RuntimeError("stage3 select_representative must return a dict")  # noqa: TRY003
                write_json(out, rep)
                return
        except ModuleNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001
            logger.warning("Step3: stage3 module failed for %s, using first-record fallback: %s", mp.material_id, str(e))

        # Fallback: first record becomes representative
        it = iter_jsonl(mp.prepped_path)
        rep = next(it, None)
        if rep is None:
            raise RuntimeError(f"Step3: no records in {mp.prepped_path}")  # noqa: TRY003
        write_json(out, rep)
