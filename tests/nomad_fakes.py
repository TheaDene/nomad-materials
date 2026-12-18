"""A fake NOMAD API client for pipeline/processing tests (no network).

Hits look like the API's for nomad_data.ARCHIVE_REQUIRED: both structures in
results.material.topology, the "original" as atoms_ref with its atoms at the
referenced path (run[0].system[0].atoms), as the API resolves it.

Two diamond-Si materials, a = 5.47 A:
  Q  entries q1, q2: topology with "original" and "conventional cell" (atoms,
     symmetry with Wyckoff sets): structure_source 'archive'
  R  entries r1, r2: topology with "original" only: cell, symmetry and
     Wyckoff sets from MatID on the original (a 2-atom primitive cell):
     structure_source 'matid'

``si_diamond_results`` is the archive ``results`` of a diamond-Si entry with
a complete conventional cell, for the other tests' fakes. ``run_pipeline``
runs the whole pipeline in one process.
"""
import numpy as np
import scipy.sparse as sp
from ase.build import bulk

# a personal access token as the action takes it
PAT = 'nomad_pat_FAKE'

A_SI = 5.47                              # Angstrom
MATERIALS = {"Q": ["q1", "q2"], "R": ["r1", "r2"]}
SOURCE = {"Q": "nomad", "R": "matid"}
ORIGINAL_REF = "/run/0/system/0/atoms"   # where NOMAD's atoms_ref points


def _material(mid):
    return {"material_id": mid, "elements": ["Si"]}


SI_DIAMOND_SYMMETRY = {"space_group_number": 227, "space_group_symbol": "Fd-3m",
                       "crystal_system": "cubic", "bravais_lattice": "cF",
                       "point_group": "m-3m"}


def atoms_dict(atoms, periodic=True):
    """run.system.atoms / topology atoms (archive JSON, SI units)."""
    return {"labels": atoms.get_chemical_symbols(),
            "positions": (atoms.positions * 1e-10).tolist(),
            "lattice_vectors": (np.asarray(atoms.cell) * 1e-10).tolist(),
            "periodic": [periodic] * 3}


def conventional_topology(at, symmetry=None, wyckoff=True) -> dict:
    """The "conventional cell" topology entry NOMAD writes for ``at``."""
    sym = dict(symmetry or SI_DIAMOND_SYMMETRY)
    if wyckoff:
        sym["wyckoff_sets"] = [{"wyckoff_letter": "a", "element": "Si",
                                "indices": list(range(len(at)))}]
    return {"label": "conventional cell", "atoms": atoms_dict(at), "symmetry": sym}


def original_topology(ref=ORIGINAL_REF) -> dict:
    return {"label": "original", "atoms_ref": ref}


def si_diamond_results(at, material_id=None, *, original_ref=None) -> dict:
    """``results`` of a diamond-Si archive whose topology has a conventional
    cell (``at``, cubic) with symmetry and Wyckoff sets: everything taken
    from the archive. With ``original_ref``, an "original" entry first."""
    topology = ([original_topology(original_ref)] if original_ref else []) \
        + [conventional_topology(at)]
    material = {"elements": ["Si"], "symmetry": dict(SI_DIAMOND_SYMMETRY),
                "topology": topology}
    if material_id is not None:
        material["material_id"] = material_id
    return {"material": material}


def _run(prim):
    return [{"system": [{"is_representative": True, "atoms": atoms_dict(prim)}]}]


def nomad_cell_hit(eid, mid):
    at = bulk("Si", "diamond", a=A_SI, cubic=True)
    return {"entry_id": eid, "archive": {
        "metadata": {"entry_id": eid},
        "results": si_diamond_results(at, mid, original_ref=ORIGINAL_REF),
        "run": _run(bulk("Si", "diamond", a=A_SI))}}


def no_cell_hit(eid, mid):
    """Topology with the original only (atoms by reference)."""
    return {"entry_id": eid, "archive": {
        "metadata": {"entry_id": eid},
        "results": {"material": {**_material(mid),
                                 "topology": [original_topology()]}},
        "run": _run(bulk("Si", "diamond", a=A_SI))}}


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


CONFIG = '{"material_ids": ["Q", "R"], "max_per_material": 5}\n'


def run_pipeline(cfg, archives, *, key="run", client=None, make_calc=None,
                 logger=None, timer=None, **options):
    """The whole pipeline in one process (runner.run_materials) for a config
    dict, with the entry point's defaults and ``options`` (k, cache_dir,
    data_dir, ...); fills ``archives`` ({material_id: EntryArchive}). Runs
    with the same ``cache_dir`` share its stores (one work dir per ``key``).
    Returns the process_materials report."""
    from nomad_materials.data_processing.materials_db import runner
    from nomad_materials.pipeline_options import PipelineOptions

    opts = runner.RunOptions.from_mapping(PipelineOptions(**options).model_dump())
    entry_ids = {m: a.metadata.entry_id if a.metadata is not None else None
                 for m, a in archives.items()}
    return runner.run_materials(
        opts, cfg, key=key,
        make_client=(lambda cfg: client) if client is not None else None,
        archives=archives, entry_ids=entry_ids, make_calc=make_calc,
        logger=logger, timer=timer)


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


class HangingCalc(FakeCalc):
    """FakeCalc that never finishes for representatives of material R
    (entries r1, r2): a pathological structure."""

    def describe(self, entry):
        if str(entry.get("entry_id", "")).startswith("r"):
            import time
            time.sleep(3600)
        return super().describe(entry)


def pool_task(task):
    """process_pool tests: ('ok', x) -> x * 2; ('sleep', s); ('die',);
    ('raise',); ('main',) -> runs on the main thread?"""
    import os
    import time

    kind = task[0]
    if kind == "main":
        import threading
        return threading.current_thread() is threading.main_thread()
    if kind == "sleep":
        time.sleep(task[1])
        return "slept"
    if kind == "die":
        os._exit(3)
    if kind == "raise":
        raise ValueError("bad task")
    return task[1] * 2


class ChildOnlyCalc(HangingCalc):
    """HangingCalc that refuses to compute in the process whose pid is in
    MBTR_PARENT_PID: proves the MBTR rows come from the compute workers."""

    def describe(self, entry):
        import os

        if os.environ.get("MBTR_PARENT_PID") == str(os.getpid()):
            raise AssertionError("MBTR computed in the parent process")
        return super().describe(entry)
