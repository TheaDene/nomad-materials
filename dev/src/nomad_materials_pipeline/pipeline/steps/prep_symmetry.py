from __future__ import annotations

from dataclasses import dataclass

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.paths import GlobalPaths, MaterialPaths
from nomad_materials_pipeline.util import import_module_from_repo_root, iter_jsonl, write_jsonl


@dataclass(frozen=True)
class Step2PrepSymmetry:
    name: str = "step2_prep_symmetry"

    def run_for_material(self, cfg: PipelineConfig, g: GlobalPaths, mp: MaterialPaths, logger) -> None:
        out = mp.prepped_path
        if cfg.skip_existing and out.exists():
            return

        if not mp.structures_path.exists():
            raise FileNotFoundError(f"Step2: missing input structures: {mp.structures_path}")

        from pathlib import Path
        repo_root = Path.cwd()

        try:
            mod = import_module_from_repo_root(repo_root, cfg.stage2_module)
            if hasattr(mod, "prep_structures"):
                logger.info("Step2: using %s.prep_structures for %s", cfg.stage2_module, mp.material_id)
                # Expected signature examples:
                #   prep_structures(in_path, out_path, **kwargs)
                mod.prep_structures(
                    in_path=str(mp.structures_path),
                    out_path=str(out),
                    symmetry_tol=cfg.symmetry_tol,
                    max_atoms=cfg.max_atoms,
                    vpa_min=cfg.vpa_min,
                    vpa_max=cfg.vpa_max,
                    max_vacuum_ratio=cfg.max_vacuum_ratio,
                )
                return
        except ModuleNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001
            logger.warning("Step2: stage2 module failed for %s, doing pass-through: %s", mp.material_id, str(e))

        # Fallback: pass-through
        write_jsonl(out, iter_jsonl(mp.structures_path))
