from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import pandas as pd

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.io.nomad_api import NomadClient
from nomad_materials_pipeline.paths import GlobalPaths
from nomad_materials_pipeline.util import write_json


@dataclass(frozen=True)
class Step0RankMaterials:
    name: str = "step0_rank_materials"

    def run(self, cfg: PipelineConfig, g: GlobalPaths, logger) -> Any:  # noqa: ANN401
        client = NomadClient(base_url=cfg.base_url, owner=cfg.owner)

        logger.info("Step0: fetching top %d material_ids...", cfg.top_material_ids)
        material_ids = client.fetch_top_material_ids(cfg.top_material_ids, elements=cfg.elements)
        logger.info("Step0: got %d material_ids", len(material_ids))

        rows: List[Dict[str, Any]] = []
        failures = 0

        for mid in material_ids:
            try:
                s = client.fetch_material_stats(mid)
                rows.append(s)
            except Exception as e:  # noqa: BLE001
                failures += 1
                logger.warning("Step0: failed fetch_material_stats for %s: %s", mid, str(e))

        if not rows:
            raise RuntimeError("Step0: no stats collected (all failed?)")  # noqa: TRY003

        df = pd.DataFrame(rows)

        # Score (simple, readable heuristic; keep it explicit)
        # You can change this later without affecting structure.
        df["score"] = (
            df["n_entries"].astype(float).clip(lower=1).apply(lambda x: float(x)).map(lambda x: __import__("math").log10(x + 1))
            + df["n_unique_authors"].astype(float).map(lambda x: __import__("math").log10(x + 1))
            + df["n_unique_uploads"].astype(float).map(lambda x: __import__("math").log10(x + 1))
            + df["n_unique_codes"].astype(float).map(lambda x: __import__("math").log10(x + 1))
        )

        df = df.sort_values("score", ascending=False)

        g.ranked_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(g.ranked_csv, index=False)
        logger.info("Step0: wrote ranked CSV: %s", str(g.ranked_csv))

        # Threshold filter
        passing = df[
            (df["n_unique_authors"] >= cfg.min_authors)
            & (df["n_unique_uploads"] >= cfg.min_uploads)
            & (df["n_unique_codes"] >= cfg.min_codes)
        ]

        selected = passing["material_id"].head(cfg.analyze_top).tolist()

        payload = {
            "selected_material_ids": selected,
            "n_candidates": int(len(df)),
            "n_passing": int(len(passing)),
            "n_failures": int(failures),
            "thresholds": {
                "min_authors": cfg.min_authors,
                "min_uploads": cfg.min_uploads,
                "min_codes": cfg.min_codes,
            },
        }
        write_json(g.selected_ids_json, payload)
        logger.info("Step0: wrote selection: %s", str(g.selected_ids_json))

        return type(
            "StepResult",
            (),
            {"name": self.name, "outputs": [str(g.ranked_csv), str(g.selected_ids_json)], "summary": payload},
        )()
