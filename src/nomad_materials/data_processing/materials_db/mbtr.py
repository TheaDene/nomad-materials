"""
Per-structure MBTR descriptor for the nomad-materials similarity pipeline.

Port of mbtr_common.py / calc_mbtr_chunked.py with one change in shape: the
dscribe k2/k3 descriptors are built ONCE per worker process and then applied
to one structure at a time (``MBTRCalculator.compute``). Batching only ever
changed progress-bar granularity in the scripts (each structure's descriptor is
independent), so computing one at a time gives bit-identical rows and lets the
caller persist results as they arrive instead of after a whole chunk.

The descriptor layout (number of columns) depends on the species list, so it
must be FIXED for the lifetime of a feature store. ``config_hash`` covers the
species list, MBTR_CONFIG, FILTER_CONFIG, DESCRIPTOR_VERSION and the dscribe
version; the store refuses rows whose hash differs from its own (see
store.py), which is what triggers a full recompute after any descriptor change.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

MBTR_CONFIG = {
    "geometry": {
        "k2": {"function": "distance"},
        "k3": {"function": "angle"},
    },
    "grid": {
        "k2": {"min": 0, "max": 10.0, "n": 200, "sigma": 0.08},
        "k3": {"min": 0.0, "max": 180.0, "n": 90, "sigma": 2.0},
    },
    "weighting": {
        "k2": {"function": "exp", "scale": 0.7, "threshold": 1e-3},
        # threshold 1e-4: triplets with perimeter <= ln(1e4)/0.5 = 18.42 A.
        # With 1e-3 (13.82 A) bcc K/Rb/Cs had an empty k3 (smallest triangle
        # a*(sqrt(3)+1): 14.4 / 15.5 / 16.8 A at PBE lattice constants)
        "k3": {"function": "exp", "scale": 0.5, "threshold": 1e-4},
    },
    "normalization": "l2",
    "periodic": True,
    "sparse": True,
    "dtype": "float32",
}

FILTER_CONFIG = {
    "max_atoms": 400,
    "vpa_min": 1.0,
    "vpa_max": 200.0,
    # off on purpose, see mbtr_common.py (2026-09-18): high cell-length ratios
    # in the dataset were real anisotropic bulk materials, not vacuum padding
    "max_vacuum_ratio": None,
}


# Version of the code that turns a stored record into a feature row. It is
# part of config_hash, so bumping it invalidates every cached row and
# rejection. BUMP IT whenever mbtr.py logic (MBTRCalculator.compute,
# normalisation), the filters (filter_atoms_for_mbtr), as_csr_row or the
# record -> Atoms conversion (nomad_data.representative_structure_json,
# atoms_from_representative_structure) changes.
#   1  (unversioned) original port
#   2  empty k3 term detected before normalisation: rejected as EMPTY_K3
#      instead of 'non-finite-descriptor'
#   3  k3 weighting threshold 1e-3 -> 1e-4 (perimeter cutoff 13.82 -> 18.42 A);
#      MBTR computed over the species of each structure and mapped into the
#      global layout (rows bit-identical to version 2 at equal settings);
#      empty k2 rejected as EMPTY_K2
#   4  l2 norm over the non-zero values only (no dense array of the global
#      width per structure): rows equal dscribe's up to float32 rounding
#      (relative ~1e-7) instead of bit-identical. Introduced together with
#      the fixed species list of all 118 elements (entry point default 'all')
DESCRIPTOR_VERSION = 4

# reason prefix for a descriptor computation that raised (as opposed to a
# structure the filter rejects): retried next time, never cached
FAILED_PREFIX = "mbtr-failed"
MIN_CELL_LENGTH = 1e-12          # below: a degenerate cell (Angstrom)

# no atom triplet has a k3 weight above the threshold, i.e. every triangle
# perimeter (periodic images included) exceeds -ln(threshold)/scale (18.42 A
# for MBTR_CONFIG): the k3 term is empty and cannot be L2-normalised
EMPTY_K3 = "empty-k3: no atom triplet within the k3 cutoff"
# same for k2 (no atom pair within the k2 cutoff; in practice caught by the
# filters first). Before version 3 this came out as 'non-finite-descriptor'.
EMPTY_K2 = "empty-k2: no atom pair within the k2 cutoff"


def dscribe_version() -> str:
    from importlib.metadata import version
    return version("dscribe")


def as_csr_row(X) -> sp.csr_matrix:
    """dscribe output for ONE structure -> 1 x d scipy CSR.

    For a single system dscribe returns a 1-D array (also when given a list
    of one): a pydata ``sparse.COO`` with sparse=True, a numpy array
    otherwise. ``COO.tocsr()`` only works on 2-D arrays, hence the reshape."""
    if getattr(X, "ndim", 2) == 1:
        X = X.reshape((1, X.shape[0]))
    if hasattr(X, "tocsr"):
        return sp.csr_matrix(X.tocsr())
    return sp.csr_matrix(np.asarray(X).reshape(1, -1))


def config_hash(species: Sequence[str], mbtr_config: dict = MBTR_CONFIG,
                filter_config: dict = FILTER_CONFIG) -> str:
    """Stable 16-hex-digit id of everything that changes a feature row."""
    payload = json.dumps(
        {"species": list(species), "mbtr": mbtr_config, "filter": filter_config,
         "descriptor_version": DESCRIPTOR_VERSION, "dscribe": dscribe_version()},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# filtering (unchanged logic from mbtr_common.filter_atoms_for_mbtr)
# --------------------------------------------------------------------------- #
def _vacuum_ratio(a: float, b: float, c: float) -> float:
    mn, mx = min(a, b, c), max(a, b, c)
    return float("inf") if mn <= MIN_CELL_LENGTH else mx / mn


def filter_atoms_for_mbtr(atoms, *, species_set, k2_max_dist, max_atoms=None,  # noqa: PLR0911, PLR0912 - one step-by-step procedure
                          vpa_min=None, vpa_max=None, max_vacuum_ratio=None,
                          min_pair_dist=1e-6):
    """(ok, reason). Rejects structures MBTR cannot describe sensibly."""
    from scipy.spatial.distance import pdist

    if len(atoms) == 0:
        return False, "no-atoms"
    unknown = set(atoms.get_chemical_symbols()) - species_set
    if unknown:
        return False, f"unknown-species:{sorted(unknown)}"
    if max_atoms is not None and len(atoms) > max_atoms:
        return False, f"too-many-atoms>{max_atoms}"
    pos = atoms.positions
    if not np.isfinite(pos).all():
        return False, "non-finite-positions"
    if not all(bool(x) for x in atoms.pbc):
        return False, "non-3D-periodic"
    if getattr(atoms.cell, "rank", 0) < 3:  # noqa: PLR2004 - three dimensions
        return False, "no-3D-cell"
    try:
        vol = atoms.get_volume()
    except Exception:
        return False, "volume-undefined"
    if not np.isfinite(vol) or vol <= 0:
        return False, "invalid-volume"
    vpa = vol / len(atoms)
    if vpa_min is not None and vpa < vpa_min:
        return False, f"vpa-too-small<{vpa_min}"
    if vpa_max is not None and vpa > vpa_max:
        return False, f"vpa-too-large>{vpa_max}"
    if max_vacuum_ratio is not None:
        a, b, c = atoms.cell.cellpar()[:3]
        if _vacuum_ratio(float(a), float(b), float(c)) > max_vacuum_ratio:
            return False, f"vacuum-ratio>{max_vacuum_ratio}"
    if len(atoms) > 1 and np.any(pdist(pos) < min_pair_dist):
        return False, "overlapping-atoms"
    if len(atoms) > 1:
        try:
            dmat = atoms.get_all_distances(mic=True)
        except Exception:
            return False, "distance-computation-failed"
        pair = dmat[np.triu_indices(len(atoms), k=1)]
        if pair.size == 0:
            return False, "no-pair-distances"
        if not np.isfinite(pair).all():
            return False, "non-finite-distances"
        if np.all(pair > k2_max_dist):
            return False, f"all-distances>k2-max:{k2_max_dist}"
    return True, None


# --------------------------------------------------------------------------- #
@dataclass
class MBTRResult:
    """One structure. ``row`` is a 1 x n_features CSR, or None if rejected."""
    row: sp.csr_matrix | None
    reason: str | None = None
    natoms: int = 0
    elements: list[str] = field(default_factory=list)


def _global_index_map(local, glob, species, k: int) -> np.ndarray:
    """Column of the global layout for every column of the ``local`` term
    (a dscribe MBTR over the subset ``species``)."""
    from itertools import product

    m = np.full(local.get_number_of_features(), -1, dtype=np.int64)
    for combo in product(species, repeat=k):
        ls, gs = local.get_location(combo), glob.get_location(combo)
        m[ls] = np.arange(gs.start, gs.stop)
    if (m < 0).any():
        raise RuntimeError(f"unmapped k{k} columns for species {species}")
    return m


def _l2_global_row(dense: np.ndarray, imap: np.ndarray, n_global: int):
    """Un-normalised dense term over a species subset -> L2-normalised
    1 x n_global CSR in the global layout, or None if the term is empty.

    Equal to dscribe 2.1.2 MBTR(normalization="l2") over the global species
    list up to float32 rounding (relative ~1e-7), not bit-identical: dscribe
    takes the norm of the GLOBAL dense array, a BLAS dot whose summation
    order depends on where the values sit. Here the norm is taken over the
    non-zero values only (in float64), which avoids allocating a dense array
    of the global width per structure (~75 M floats for k3 at 118 species).
    Exact zeros are dropped as format_array does."""
    nz = np.flatnonzero(dense)
    if nz.size == 0:
        return None
    gidx, vals = imap[nz], dense[nz]
    norm = np.linalg.norm(vals.astype(np.float64))
    vals = (vals / norm).astype(dense.dtype)
    order = np.argsort(gidx, kind="stable")
    gidx, vals = gidx[order], vals[order]
    keep = vals != 0
    gidx, vals = gidx[keep], vals[keep]
    return sp.csr_matrix((vals, gidx.astype(np.int32), np.array([0, len(vals)])),
                         shape=(1, n_global))


class MBTRCalculator:
    """Describe one structure at a time.

    The feature layout is that of dscribe's MBTR over the full ``species``
    list (k2 then k3 columns), but each structure is computed with an MBTR
    over only the species it contains (built once per species set and
    cached), and its columns are mapped into the full layout. dscribe builds
    a dense vector of the full length per structure (9.4 M floats for k3 at
    59 species, ~1.5 GB at 118), which was a fixed ~0.2 s per structure; the
    subset MBTR avoids that. Rows equal dscribe's up to float32 rounding
    (see _l2_global_row).
    Not thread-safe; create one per worker process.
    """

    _MAX_SUBSETS = 512          # cached per-species-set descriptors

    def __init__(self, species: Sequence[str], mbtr_config: dict = MBTR_CONFIG,
                 filter_config: dict = FILTER_CONFIG):
        from dscribe.descriptors import MBTR

        self.species = list(species)
        self.species_set = set(self.species)
        self.mbtr_config = mbtr_config
        self.filter_config = filter_config
        self.hash = config_hash(self.species, mbtr_config, filter_config)
        self._l2 = mbtr_config["normalization"] == "l2"
        # global descriptors: layout (get_location, n_features); create() is
        # only called on them when normalization is not "l2"
        self._k2 = self._mbtr(MBTR, "k2", self.species, mbtr_config["normalization"])
        self._k3 = self._mbtr(MBTR, "k3", self.species, mbtr_config["normalization"])
        self.k2_dim = self._k2.get_number_of_features()
        self.k3_dim = self._k3.get_number_of_features()
        self.n_features = self.k2_dim + self.k3_dim
        self._subsets: dict[tuple, tuple] = {}

    def _mbtr(self, MBTR, term, species, normalization):
        c = self.mbtr_config
        return MBTR(geometry=c["geometry"][term], grid=c["grid"][term],
                    weighting=c["weighting"][term], species=list(species),
                    periodic=c["periodic"], normalization=normalization,
                    sparse=False, dtype=c.get("dtype", "float64"))

    def _subset(self, elements: tuple):
        """(k2, k3 un-normalised MBTRs over ``elements``, their column maps)."""
        got = self._subsets.get(elements)
        if got is None:
            from dscribe.descriptors import MBTR

            k2 = self._mbtr(MBTR, "k2", elements, "none")
            k3 = self._mbtr(MBTR, "k3", elements, "none")
            got = (k2, k3, _global_index_map(k2, self._k2, elements, 2),
                   _global_index_map(k3, self._k3, elements, 3))
            if len(self._subsets) >= self._MAX_SUBSETS:
                self._subsets.pop(next(iter(self._subsets)))
            self._subsets[elements] = got
        return got

    def compute(self, atoms) -> MBTRResult:  # noqa: PLR0911 - one step-by-step procedure
        """Descriptor of one ``ase.Atoms``. Never raises for bad structures:
        rejections come back with ``row=None`` and a reason."""
        from ase import Atoms

        # geometry only: momenta/velocities/calculator trip dscribe up
        atoms = Atoms(numbers=atoms.numbers, positions=atoms.positions,
                      cell=atoms.cell, pbc=atoms.pbc)
        elements = sorted(set(atoms.get_chemical_symbols()))
        fc = self.filter_config
        ok, reason = filter_atoms_for_mbtr(
            atoms, species_set=self.species_set,
            k2_max_dist=self.mbtr_config["grid"]["k2"]["max"],
            max_atoms=fc["max_atoms"], vpa_min=fc["vpa_min"],
            vpa_max=fc["vpa_max"], max_vacuum_ratio=fc["max_vacuum_ratio"])
        if not ok:
            return MBTRResult(None, reason, len(atoms), elements)
        try:
            if self._l2:
                k2d, k3d, m2, m3 = self._subset(tuple(elements))
                k2 = _l2_global_row(k2d.create_single(atoms), m2, self.k2_dim)
                if k2 is None:
                    return MBTRResult(None, EMPTY_K2, len(atoms), elements)
                k3 = _l2_global_row(k3d.create_single(atoms), m3, self.k3_dim)
                if k3 is None:
                    return MBTRResult(None, EMPTY_K3, len(atoms), elements)
            else:
                k2 = as_csr_row(self._k2.create(atoms, n_jobs=1))
                k3 = as_csr_row(self._k3.create(atoms, n_jobs=1))
            row = sp.csr_matrix(sp.hstack([k2, k3], format="csr"))
        except Exception as exc:  # noqa: BLE001
            # an error, not a property of the structure: the caller logs it
            # and does not cache it (see FAILED_PREFIX)
            return MBTRResult(None, f"{FAILED_PREFIX}:{type(exc).__name__}: "
                              f"{str(exc)[:300]}", len(atoms), elements)
        if row.nnz and not np.isfinite(row.data).all():
            return MBTRResult(None, "non-finite-descriptor", len(atoms), elements)
        if row.nnz == 0 or float(row.multiply(row).sum()) == 0.0:
            return MBTRResult(None, "zero-descriptor", len(atoms), elements)
        return MBTRResult(row, None, len(atoms), elements)


def atoms_from_representative_structure(rs: dict):
    """ase.Atoms from the ``representative_structure`` JSON (structure_builder)
    (conventional cell, Angstrom). Using exactly this cell for the MBTR makes
    the descriptor reproducible from the published entry alone."""
    from ase import Atoms

    return Atoms(
        symbols=[a["element"] for a in rs["atomic_positions"]],
        scaled_positions=np.array([a["fractional"] for a in rs["atomic_positions"]],
                                  dtype=float),
        cell=np.array(rs["lattice_vectors"], dtype=float),
        pbc=True,
    )
