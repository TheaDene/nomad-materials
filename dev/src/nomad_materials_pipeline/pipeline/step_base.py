from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.paths import GlobalPaths


@dataclass(frozen=True)
class StepResult:
    name: str
    outputs: List[str]
    summary: Dict[str, Any]


class Step(Protocol):
    name: str

    def run(self, cfg: PipelineConfig, g: GlobalPaths, logger) -> StepResult:  # noqa: ANN001
        ...
