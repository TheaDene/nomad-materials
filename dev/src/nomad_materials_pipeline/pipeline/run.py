from __future__ import annotations

from typing import List

from tqdm import tqdm

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.logging import setup_logging
from nomad_materials_pipeline.paths import GlobalPaths, MaterialPaths
from nomad_materials_pipeline.util import mkdir, read_json

from nomad_materials_pipeline.pipeline.steps.rank_materials import Step0RankMaterials
from nomad_materials_pipeline.pipeline.steps.fetch_structures import Step1FetchStructures
from nomad_materials_pipeline.pipeline.steps.prep_symmetry import Step2PrepSymmetry
from nomad_materials_pipeline.pipeline.steps.build_prototypes import Step3BuildPrototypes
from nomad_materials_pipeline.pipeline.steps.build_archives import Step4BuildArchives


def run_pipeline(cfg: PipelineConfig) -> None:
    root = cfg.workdir.resolve()
    g = GlobalPaths(root=root)

    mkdir(g.rank_dir)
    mkdir(g.structures_dir)
    mkdir(g.prepped_dir)
    mkdir(g.prototypes_dir)
    mkdir(g.reps_dir)
    mkdir(g.archives_dir)

    logger = setup_logging(g.logs_dir)

    # Instantiate steps
    step0 = Step0RankMaterials()
    step1 = Step1FetchStructures()
    step2 = Step2PrepSymmetry()
    step3 = Step3BuildPrototypes()
    step4 = Step4BuildArchives()

    selected: List[str]

    if 0 in cfg.steps:
        r0 = step0.run(cfg, g, logger)
        logger.info("Step0 done: %s", r0.summary)
        selected = r0.summary["selected_material_ids"]
    else:
        # Load from disk
        if not g.selected_ids_json.exists():
            raise FileNotFoundError(f"Missing selection file: {g.selected_ids_json}")
        selected = read_json(g.selected_ids_json)["selected_material_ids"]

    selected = selected[: cfg.analyze_top]

    for material_id in tqdm(selected, desc="Materials", unit=" material"):
        mp = MaterialPaths(g=g, material_id=material_id)

        if 1 in cfg.steps:
            step1.run_for_material(cfg, g, mp, logger)

        if 2 in cfg.steps:
            step2.run_for_material(cfg, g, mp, logger)

        if 3 in cfg.steps:
            step3.run_for_material(cfg, g, mp, logger)

        if 4 in cfg.steps:
            step4.run_for_material(cfg, g, mp, logger)

    logger.info("Pipeline done. workdir=%s", str(root))
