from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GlobalPaths:
    root: Path

    @property
    def rank_dir(self) -> Path:
        return self.root / "00_rank"

    @property
    def ranked_csv(self) -> Path:
        return self.rank_dir / "ranked_materials.csv"

    @property
    def selected_ids_json(self) -> Path:
        return self.rank_dir / "selected_material_ids.json"

    @property
    def structures_dir(self) -> Path:
        return self.root / "01_structures"

    @property
    def prepped_dir(self) -> Path:
        return self.root / "02_prepped"

    @property
    def prototypes_dir(self) -> Path:
        return self.root / "03_prototypes"

    @property
    def reps_dir(self) -> Path:
        return self.prototypes_dir / "representatives"

    @property
    def archives_dir(self) -> Path:
        return self.root / "04_archives"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"


@dataclass(frozen=True)
class MaterialPaths:
    g: GlobalPaths
    material_id: str

    @property
    def structures_path(self) -> Path:
        return self.g.structures_dir / f"{self.material_id}.jsonl"

    @property
    def prepped_path(self) -> Path:
        return self.g.prepped_dir / f"{self.material_id}.jsonl"

    @property
    def representative_path(self) -> Path:
        # Single representative per material_id (you can extend to multiple later)
        return self.g.reps_dir / f"{self.material_id}.json"

    @property
    def archive_path(self) -> Path:
        return self.g.archives_dir / f"{self.material_id}.archive.json"
