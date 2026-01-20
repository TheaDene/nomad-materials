#!/usr/bin/env python3
import json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np


def drop_volume_outliers(members: list[dict], factor: float = 2.5) -> list[dict]:
    vpas = [r.get("volume_per_atom_A3") for r in members if isinstance(r.get("volume_per_atom_A3"), (int, float))]
    if len(vpas) < 3:
        return members  # not enough stats; keep all
    med = float(np.median(vpas))
    if med <= 0 or not np.isfinite(med):
        return members
    keep = []
    for r in members:
        v = r.get("volume_per_atom_A3")
        if not isinstance(v, (int, float)):
            continue
        if float(v) <= factor * med:
            keep.append(r)
    # fallback: never drop everything
    return keep if keep else members

def wyckoff_multiset(rec: dict) -> tuple:
    sym = rec.get("symmetry") or {}
    wl = (sym.get("wyckoff_letters") or {}).get("primitive")
    if not wl:
        wl = (sym.get("wyckoff_letters") or {}).get("original")
    if not wl:
        return tuple()
    c = Counter(wl)
    # sorted tuple like (("a",2),("b",2))
    return tuple(sorted(c.items(), key=lambda x: x[0]))

def get_standard_cellpar(rec: dict) -> dict | None:
    std = rec.get("standard_conventional")
    if isinstance(std, dict):
        cp = std.get("cellpar")
        if isinstance(cp, dict) and all(k in cp for k in ("a", "b", "c", "alpha", "beta", "gamma")):
            return cp
    return None

def prototype_key(rec: dict) -> tuple:
    return (
        rec.get("reduced_formula"),
        rec.get("space_group_number"),
        rec.get("bravais_lattice"),
        wyckoff_multiset(rec),
    )


def is_usable(rec: dict) -> bool:
    return bool(rec.get("keep")) and rec.get("symmetry") is not None


def pick_representative(records: list[dict]) -> dict:
    # compute median V/atom for tie-break
    vpas = [r.get("volume_per_atom_A3") for r in records if isinstance(r.get("volume_per_atom_A3"), (int, float))]
    med_vpa = float(np.median(vpas)) if vpas else None

    def sort_key(r: dict):
        e = r.get("energy_per_atom")
        # NOMAD energies can be None; prefer real energies
        has_e = 0 if isinstance(e, (int, float)) else 1
        e_val = float(e) if isinstance(e, (int, float)) else float("inf")

        n = r.get("n_atoms")
        n_val = int(n) if isinstance(n, int) else 10**9

        v = r.get("volume_per_atom_A3")
        if med_vpa is None or not isinstance(v, (int, float)):
            v_dist = float("inf")
        else:
            v_dist = abs(float(v) - med_vpa)

        return (has_e, e_val, n_val, v_dist)

    return sorted(records, key=sort_key)[0]


def summarize_material(material_id: str, records: list[dict], max_prototypes: int) -> dict:
    usable = [r for r in records if is_usable(r)]
    if not usable:
        return {
            "material_id": material_id,
            "n_records_total": len(records),
            "n_records_usable": 0,
            "prototypes": [],
            "representative": None,
        }

    # cluster
    clusters = defaultdict(list)
    for r in usable:
        clusters[prototype_key(r)].append(r)

    # per-prototype V/atom outlier rejection
    for k in list(clusters.keys()):
        clusters[k] = drop_volume_outliers(clusters[k], factor=2.5)
        if not clusters[k]:
            del clusters[k]


    # rank prototypes by count
    ranked = sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True)
    if not ranked:
        return {
            "material_id": material_id,
            "n_records_total": len(records),
            "n_records_usable": len(usable),
            "prototypes": [],
            "representative": None,
        }

    prototypes = []
    for key, members in ranked[:max_prototypes]:
        rep = pick_representative(members)
        (red_formula, sg_num, bravais, wyck_mset) = key
        cellpar = get_standard_cellpar(rep)

        prototypes.append({
            "prototype_key": {
                "reduced_formula": red_formula,
                "space_group_number": sg_num,
                "bravais_lattice": bravais,
                "wyckoff_primitive_multiset": list(wyck_mset),
            },
            "standard_conventional_cellpar": cellpar,
            "count": len(members),
            "representative_entry_id": rep.get("entry_id"),
            "representative_energy_per_atom": rep.get("energy_per_atom"),
            "representative_n_atoms": rep.get("n_atoms"),
            "representative_volume_per_atom_A3": rep.get("volume_per_atom_A3"),
            "space_group_symbol": rep.get("space_group_symbol"),
        })

    # choose dominant prototype representative
    dominant_rep = pick_representative(ranked[0][1])

    return {
        "material_id": material_id,
        "n_records_total": len(records),
        "n_records_usable": len(usable),
        "dominant_prototype_count": len(ranked[0][1]),
        "prototypes": prototypes,
        "representative": {
            "entry_id": dominant_rep.get("entry_id"),
            "atoms_labels": dominant_rep.get("atoms_labels"),
            "atoms_positions": dominant_rep.get("atoms_positions"),
            "lattice_vectors": dominant_rep.get("lattice_vectors"),
            "periodic": dominant_rep.get("periodic"),
            "energy_per_atom": dominant_rep.get("energy_per_atom"),
            "band_gap": dominant_rep.get("band_gap"),
            "has_dos": dominant_rep.get("has_dos"),
            "reduced_formula": dominant_rep.get("reduced_formula"),
            "space_group_number": dominant_rep.get("space_group_number"),
            "space_group_symbol": dominant_rep.get("space_group_symbol"),
            "bravais_lattice": dominant_rep.get("bravais_lattice"),
            "crystal_system": dominant_rep.get("crystal_system"),
            "symmetry": dominant_rep.get("symmetry"),
            "standard_conventional_cellpar": get_standard_cellpar(dominant_rep),
        }
    }
