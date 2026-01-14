from __future__ import annotations

from dataclasses import dataclass
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional

import pandas as pd

from nomad_materials_pipeline.config import PipelineConfig
from nomad_materials_pipeline.paths import GlobalPaths, MaterialPaths
from nomad_materials_pipeline.util import iter_jsonl, read_json, write_json

_EL_RE = re.compile(r"([A-Z][a-z]?)")


def _elements_from_formula(formula: str) -> List[str]:
    """Very small parser for reduced formulas like 'Si2', 'Al2O3', 'Fe'"""
    if not formula:
        return []
    els = _EL_RE.findall(formula)
    # preserve order, unique
    seen = set()
    out: List[str] = []
    for e in els:
        if e not in seen:
            seen.add(e)
            out.append(e)
    return out


def _gui_material_url(base_url: str, material_id: str) -> str:
    # base_url default: https://nomad-lab.eu/prod/v1/api/v1
    # GUI base typically: https://nomad-lab.eu/prod/v1/gui
    u = base_url.rstrip("/")
    if u.endswith("/api/v1"):
        u = u[: -len("/api/v1")]
    return f"{u}/gui/materials/{material_id}"


def _get_nested(d: dict, path: List[str]) -> Optional[Any]:
    cur: Any = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


@lru_cache(maxsize=8)
def _load_ranked_df(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def _stats_for_material(g: GlobalPaths, material_id: str) -> Dict[str, int]:
    """Pull coverage counts from Step0 output (ranked_materials.csv)."""
    if not g.ranked_csv.exists():
        return {}
    df = _load_ranked_df(str(g.ranked_csv))
    m = df[df["material_id"] == material_id]
    if m.empty:
        return {}
    row = m.iloc[0].to_dict()

    out: Dict[str, int] = {}
    for k in ["n_entries", "n_unique_authors", "n_unique_uploads", "n_unique_codes"]:
        if k in row and row[k] == row[k]:  # not NaN
            out[k] = int(row[k])
    return out


def _most_common(values: List[Any]) -> Optional[Any]:
    if not values:
        return None
    counts: Dict[Any, int] = {}
    for v in values:
        if v is None or v == "":
            continue
        counts[v] = counts.get(v, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _most_common_symmetry(jsonl_path) -> Dict[str, Any]:
    """Best-effort: derive 'most_common' symmetry values across all records."""
    sg_sym: List[str] = []
    sg_num: List[int] = []
    crystal: List[str] = []
    bravais: List[str] = []
    pearson: List[str] = []
    proto: List[str] = []

    for rec in iter_jsonl(jsonl_path):
        sym = rec.get("results", {}).get("material", {}).get("symmetry", {})
        sg_sym.append(sym.get("space_group_symbol") or sym.get("space_group") or "")
        n = sym.get("space_group_number")
        if isinstance(n, (int, float)) and n == n:
            sg_num.append(int(n))
        crystal.append(sym.get("crystal_system") or "")
        bravais.append(sym.get("bravais_lattice") or "")
        pearson.append(sym.get("pearson_symbol") or "")
        proto.append(rec.get("prototype_label") or rec.get("prototype") or "")

    out: Dict[str, Any] = {}
    out["space_group_most_common"] = _most_common(sg_sym) or ""
    out["space_group_number_most_common"] = _most_common(sg_num)
    out["crystal_system_most_common"] = _most_common(crystal) or ""
    out["bravais_lattice_most_common"] = _most_common(bravais) or ""
    out["pearson_symbol"] = _most_common(pearson) or ""
    out["prototype_label"] = _most_common(proto) or ""
    return out


@dataclass(frozen=True)
class Step4BuildArchives:
    name: str = "step4_build_archives"

    def run_for_material(self, cfg: PipelineConfig, g: GlobalPaths, mp: MaterialPaths, logger) -> None:
        out = mp.archive_path
        if cfg.skip_existing and out.exists():
            return

        if not mp.representative_path.exists():
            raise FileNotFoundError(f"Step4: missing representative: {mp.representative_path}")

        rep = read_json(mp.representative_path)

        reduced = (
            rep.get("reduced_formula")
            or rep.get("results", {}).get("material", {}).get("chemical_formula_reduced")
            or rep.get("results", {}).get("material", {}).get("chemical_formula_descriptive")
            or ""
        )

        rep_entry_id = (
            rep.get("entry_id")
            or _get_nested(rep, ["results", "entry_id"])
            or _get_nested(rep, ["entry", "entry_id"])
            or ""
        )

        # Prefer aggregating over all prepared records, fall back to representative
        common: Dict[str, Any] = {}
        if mp.prepped_path.exists():
            try:
                common = _most_common_symmetry(mp.prepped_path)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Step4: failed computing most_common symmetry for %s: %s",
                    mp.material_id,
                    str(e),
                )

        sym = rep.get("results", {}).get("material", {}).get("symmetry", {})
        space_group_symbol = (
            common.get("space_group_most_common")
            or sym.get("space_group_symbol")
            or sym.get("space_group")
            or ""
        )
        space_group_number = common.get("space_group_number_most_common") or sym.get("space_group_number")
        crystal_system = common.get("crystal_system_most_common") or sym.get("crystal_system") or ""
        bravais = common.get("bravais_lattice_most_common") or sym.get("bravais_lattice") or ""
        pearson = common.get("pearson_symbol") or sym.get("pearson_symbol") or ""
        prototype_label = common.get("prototype_label") or rep.get("prototype_label") or rep.get("prototype") or ""

        elements = (
            rep.get("elements")
            or _get_nested(rep, ["results", "material", "elements"])
            or _elements_from_formula(reduced)
        )
        if not isinstance(elements, list):
            elements = _elements_from_formula(reduced)

        stats = _stats_for_material(g, mp.material_id)

        rep_struct = rep.get("representative_structure") or rep.get("structure")

        materials_block: Dict[str, Any] = {
            "m_def": "nomad_materials.schema_packages.materials_schema.Materials",
            "name": mp.material_id,
            "formula": reduced,
            "material_key": mp.material_id,
            "nomad_gui_url": _gui_material_url(cfg.base_url, mp.material_id),
            "elements": elements,
            "n_elements": int(len(elements)),
            "source_entry_ids": [rep_entry_id] if rep_entry_id else [],
            "representative_entry_id": rep_entry_id,
            "space_group_most_common": space_group_symbol,
            "space_group_number_most_common": (
                int(space_group_number)
                if isinstance(space_group_number, (int, float)) and space_group_number == space_group_number
                else None
            ),
            "crystal_system_most_common": crystal_system,
            "bravais_lattice_most_common": bravais,
            "pearson_symbol": pearson,
            "prototype_label": prototype_label,
        }

        # Add coverage counts if available
        materials_block.update(stats)

        if rep_struct is not None:
            materials_block["representative_structure"] = rep_struct

        archive = {
            "data": {
                "m_def": "nomad_materials.schema_packages.materials_schema.MaterialsEntry",
                "materials": materials_block,
            }
        }

        write_json(out, archive)
