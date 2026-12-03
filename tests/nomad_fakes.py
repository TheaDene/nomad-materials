"""A fake NOMAD API client for parser/processing tests (no network).

Two diamond-Si materials, a = 5.47 A:
  Q  entries q1, q2: NOMAD's conventional cell in the archive
  R  entries r1, r2: no NOMAD cell; the pipeline computes one with MatID from
     the representative run.system (a 2-atom primitive cell)
"""
import numpy as np
import scipy.sparse as sp
from ase.build import bulk

A_SI = 5.47                              # Angstrom
MATERIALS = {"Q": ["q1", "q2"], "R": ["r1", "r2"]}
SOURCE = {"Q": "nomad", "R": "matid"}


def _material(mid):
    return {"material_id": mid, "elements": ["Si"]}


def nomad_cell_hit(eid, mid):
    at = bulk("Si", "diamond", a=A_SI, cubic=True)
    return {"entry_id": eid, "archive": {"metadata": {"entry_id": eid}, "results": {
        "material": _material(mid),
        "properties": {"structures": {"structure_conventional": {
            "lattice_vectors": (np.asarray(at.cell) * 1e-10).tolist(),
            "cartesian_site_positions": (at.positions * 1e-10).tolist(),
            "species_at_sites": at.get_chemical_symbols()}}}}}}


def no_cell_hit(eid, mid):
    return {"entry_id": eid, "archive": {"metadata": {"entry_id": eid}, "results": {
        "material": _material(mid),
        "properties": {"structures": {"structure_original": {}}}}}}


def system_hit(eid, mid):
    prim = bulk("Si", "diamond", a=A_SI)
    return {"entry_id": eid, "archive": {
        "metadata": {"entry_id": eid},
        "results": {"material": _material(mid)},
        "run": [{"system": [{"is_representative": True, "atoms": {
            "labels": prim.get_chemical_symbols(),
            "positions": (prim.positions * 1e-10).tolist(),
            "lattice_vectors": (np.asarray(prim.cell) * 1e-10).tolist(),
            "periodic": [True] * 3}}]}]}}


def material_of(eid):
    return next(m for m, eids in MATERIALS.items() if eid in eids)


class FakeClient:
    n_requests = 0

    def iter_index(self, query):
        for mid, eids in MATERIALS.items():
            for eid in eids:
                yield eid, mid

    def fetch_archives(self, ids):
        return [nomad_cell_hit(e, material_of(e)) if SOURCE[material_of(e)] == "nomad"
                else no_cell_hit(e, material_of(e)) for e in ids]

    def fetch_systems(self, ids):
        return [system_hit(e, material_of(e)) for e in ids]


CONFIG = '{"material_ids": ["Q", "R"], "max_per_material": 5}\n'


class FakeCalc:
    """Fake MBTR (no dscribe): a Gaussian bump at the lattice constant
    (Angstrom) of the cell, so similarity falls off with |a1 - a2|."""
    hash, n_features, mbtr_config = "fake", 64, {}

    def __init__(self, species):
        self.species = list(species)

    def describe(self, entry):
        a = float(np.linalg.norm(entry["cell"][0]))
        x = np.exp(-0.5 * ((np.arange(self.n_features) - 100 * (a - 5.3)) / 8.0) ** 2)
        x[x < 1e-6] = 0.0
        x = (x / np.linalg.norm(x)).astype(np.float32)

        class R:
            row, reason = sp.csr_matrix(x[None, :]), None
        return R()
