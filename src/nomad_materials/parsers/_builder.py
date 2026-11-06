# nomad-materials/src/nomad_materials/parsers/_builder.py
"""
Reusable analysis core for the Materials .db parser.

This is a refactor of the original stand-alone ``build_archives.py`` script.
Everything related to the command line, DBSCAN-label loading and writing
``*.archive.json`` files has been removed; what is left are the pure, importable
helpers the parser needs:

  * element data (ase.data, with a small built-in fallback)
  * an ASE-SQLite ``.db`` reader (``read_structures``)
  * representative-entry selection within a set of structures
    (``pick_representative``)
  * formula / composition helpers
  * symmetry + conventional-cell analysis via MatID (NOMAD's engine) with a
    spglib fallback (``symmetry_and_topology``)
  * a builder for the ``representative_structure`` JSON the schema's
    ``normalize`` consumes (``representative_structure``)

All optional dependencies (ase, matid, spglib, nomad) are imported defensively,
so importing this module never fails just because one of them is missing; the
relevant feature simply degrades to ``None``.
"""
from __future__ import annotations

import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AMU_KG = 1.66053906660e-27  # kg per atomic mass unit
ANG_M = 1.0e-10             # metres per angstrom

_warned: set[str] = set()


def _warn_once(logger, tag: str, msg: str) -> None:
    """Emit a warning at most once per tag. Uses the NOMAD logger when given."""
    if tag in _warned:
        return
    _warned.add(tag)
    if logger is not None:
        logger.warning(msg)


# --------------------------------------------------------------------------- #
# element data: prefer ase.data, fall back to a small built-in table
# --------------------------------------------------------------------------- #
try:
    from ase.data import atomic_masses as _ASE_MASS
    from ase.data import atomic_names as _ASE_NAME
    from ase.data import chemical_symbols as _ASE_SYM

    _HAVE_ASE = True
except Exception:
    _HAVE_ASE = False
    _FALLBACK = {
        1: ('H', 'Hydrogen', 1.008), 6: ('C', 'Carbon', 12.011),
        7: ('N', 'Nitrogen', 14.007), 8: ('O', 'Oxygen', 15.999),
        13: ('Al', 'Aluminium', 26.9815385), 14: ('Si', 'Silicon', 28.085),
        15: ('P', 'Phosphorus', 30.973761998), 16: ('S', 'Sulfur', 32.06),
        22: ('Ti', 'Titanium', 47.867), 26: ('Fe', 'Iron', 55.845),
        29: ('Cu', 'Copper', 63.546), 30: ('Zn', 'Zinc', 65.38),
        31: ('Ga', 'Gallium', 69.723), 32: ('Ge', 'Germanium', 72.630),
        33: ('As', 'Arsenic', 74.921595),
    }


def elem_symbol(z: int) -> str:
    if _HAVE_ASE:
        return _ASE_SYM[z]
    if z in _FALLBACK:
        return _FALLBACK[z][0]
    return f'X{z}'


def elem_name(z: int):
    if _HAVE_ASE:
        return _ASE_NAME[z].capitalize()
    return _FALLBACK[z][1] if z in _FALLBACK else None


def elem_mass_amu(z: int):
    if _HAVE_ASE:
        return float(_ASE_MASS[z])
    if z in _FALLBACK:
        return _FALLBACK[z][2]
    return None


# ASE stores the per-row ``data`` dict in the BLOB column, encoded with its own
# binary format for db version >= 9 and as JSON text for older files. The
# decoder lives in different modules across ASE versions, hence the chain.
try:
    from ase.db.core import bytes_to_object as _bytes_to_object
except Exception:
    try:
        from ase.io.ulm import bytes_to_object as _bytes_to_object
    except Exception:
        _bytes_to_object = None


_SYM_TO_Z = None


def _sym_to_z(sym: str) -> int:
    global _SYM_TO_Z
    if _SYM_TO_Z is None:
        if _HAVE_ASE:
            _SYM_TO_Z = {s: i for i, s in enumerate(_ASE_SYM)}
        else:
            _SYM_TO_Z = {v[0]: k for k, v in _FALLBACK.items()}
    return _SYM_TO_Z.get(sym, 0)


# --------------------------------------------------------------------------- #
# ASE-SQLite .db reader
# --------------------------------------------------------------------------- #
# Tables that make a SQLite file an ASE database (the minimum this reader
# needs). Checked before any data query so that arbitrary SQLite files are
# never claimed by the parser and never crash it.
_ASE_TABLES = frozenset({'systems', 'text_key_values'})


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite db strictly read-only.

    A plain ``sqlite3.connect(path)`` opens read-write: it silently *creates*
    the file when the path does not exist and may drop journal/WAL files next
    to the mainfile. A parser must never be able to touch the mainfile, hence
    the ``mode=ro`` URI.
    """
    return sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)


def _is_ase_db(cur: sqlite3.Cursor) -> bool:
    tables = {r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    return _ASE_TABLES <= tables


# Per-row metadata written by the offline augmentation step (augment_db.py).
# Present only in pre-augmented dbs (one row per material_id); absent keys
# simply do not appear in the returned 'augment' dict.
#
# NOTE: 'source_entry_ids' used to be listed here, but ASE writes it into the
# row's ``data`` BLOB, not into text_key_values -- so the lookup never matched
# and materials.source_entry_ids was silently left empty on every augmented db.
# It now arrives via _decode_row_data() below, as a real list.
_AUG_TEXT_KEYS = (
    'representative_mode', 'dbscan_scope', 'augmented_at',
)
_AUG_NUM_KEYS = (
    'n_entries', 'n_entries_clustered', 'rep_mean_similarity', 'dbscan_eps',
    'source_n_entries_at_augment',
)

# Scalar summaries written by add_knn_to_db.py. Matched by prefix rather than
# by name because the descriptor is part of the key ('knn_elem_mean_sim',
# 'knn_blind_1_sim', 'knn_elem_samechem_n', ...) and the descriptor set is not
# fixed. '/' is the LIKE escape char so the literal '_' is not a wildcard.
_KNN_KEY_LIKE = 'knn/_%'


def _decode_row_data(blob, logger=None) -> dict:
    """Decode one ASE ``systems.data`` BLOB into a dict (``{}`` when absent).

    Never raises: a row whose data cannot be decoded simply contributes no
    extra keys, which degrades to the previous behaviour rather than failing
    the whole parse.
    """
    if blob is None:
        return {}
    try:
        if isinstance(blob, str):
            if blob in ('', 'null', '{}'):
                return {}
            from ase.io.jsonio import decode as _json_decode
            return _json_decode(blob) or {}
        if _bytes_to_object is None:
            _warn_once(logger, 'nodecoder',
                       'ASE binary decoder unavailable: row data blobs '
                       '(source_entry_ids, knn) will not be read.')
            return {}
        return _bytes_to_object(bytes(blob)) or {}
    except Exception as exc:  # noqa: BLE001
        _warn_once(logger, 'datablob',
                   f'could not decode an ASE data blob ({exc!r}); '
                   'source_entry_ids / knn skipped for the affected rows.')
        return {}


def read_db_metadata(db_path: Path, logger=None) -> dict:
    """Return the file-level ``db.metadata`` dict (``{}`` when absent).

    add_knn_to_db.py writes the kNN provenance (k, metric, species, MBTR
    config) here once per file rather than on every row, so it has to be read
    separately from the per-row scan.
    """
    try:
        con = _connect_ro(db_path)
    except sqlite3.Error:
        return {}
    try:
        row = con.execute(
            "SELECT value FROM information WHERE name='metadata'").fetchone()
    except sqlite3.Error:
        return {}
    finally:
        con.close()
    if not row or not row[0]:
        return {}
    try:
        import json
        return json.loads(row[0]) or {}
    except (ValueError, TypeError) as exc:
        _warn_once(logger, 'dbmeta',
                   f'could not decode db.metadata ({exc!r}); ignoring.')
        return {}


def read_material_ids(db_path: Path) -> dict[str, int] | None:
    """Lightweight key listing for ``is_mainfile``: ``material_id -> count``.

    Only queries the key-value tables; no geometry blobs are deserialized.
    The count is the number of db rows per material_id (raw dbs), or the
    population size from the ``n_entries`` key when present (augmented dbs,
    where every material has exactly one row) -- so the ``max_materials``
    "largest first" ranking is meaningful for both db shapes.

    Returns ``None`` when the file is not an ASE database at all (missing
    ASE tables, unreadable, ...) -- the parser then does NOT match -- and an
    empty dict when it IS an ASE db that simply carries no ``material_id``
    keys (matched as a single synthetic material).
    """
    try:
        con = _connect_ro(db_path)
    except sqlite3.Error:
        return None
    try:
        cur = con.cursor()
        if not _is_ase_db(cur):
            return None
        mid_by_rid = {rid: v for v, rid in cur.execute(
            "SELECT value,id FROM text_key_values WHERE key='material_id'")
            if v}
        pop_by_rid = {rid: int(v) for v, rid in cur.execute(
            "SELECT value,id FROM number_key_values WHERE key='n_entries'")
            if v is not None}
        counts: Counter = Counter()
        for rid, m in mid_by_rid.items():
            counts[m] += pop_by_rid.get(rid, 1)
        return dict(counts)
    except sqlite3.Error:
        return None
    finally:
        con.close()


def read_structures(db_path: Path, logger=None):
    """Read an ASE-SQLite ``.db``.

    Returns ``(structs, mid_to_entries)`` where ``structs`` maps
    ``entry_id -> dict(numbers, positions[A], cell[A], pbc, natoms,
    material_id, augment)`` and ``mid_to_entries`` maps
    ``material_id -> [entry_id, ...]``.

    Two db shapes are supported transparently:

      * raw dbs: one row per source calculation, keyed by ``entry_id``;
        ``augment`` is an empty dict.
      * pre-augmented dbs (``augment_db.py``): one row per ``material_id``,
        keyed by ``representative_entry_id`` (no ``entry_id`` key exists);
        ``augment`` carries the offline selection metadata
        (representative_mode, dbscan_eps, n_entries, ...).

    ``augment`` merges three sources: the scalar key-value tables, the
    ``knn_*`` scalars written by add_knn_to_db.py, and the decoded per-row
    ``data`` blob (``source_entry_ids`` and the ``knn`` neighbour lists).

    Degrades gracefully: if the file is not an ASE db (or unreadable), a
    warning is logged and ``({}, {})`` is returned instead of raising.
    """
    try:
        con = _connect_ro(db_path)
    except sqlite3.Error as exc:
        _warn_once(logger, 'dbopen',
                   f'could not open {db_path} read-only ({exc!r}); skipping.')
        return {}, defaultdict(list)
    cur = con.cursor()
    try:
        if not _is_ase_db(cur):
            _warn_once(logger, 'notase',
                       f'{db_path} is SQLite but not an ASE database '
                       '(missing systems/text_key_values tables); skipping.')
            return {}, defaultdict(list)
        eid = {r[0]: r[1] for r in cur.execute(
            "SELECT id,value FROM text_key_values WHERE key='entry_id'")}
        if not eid:
            # pre-augmented db: one row per material_id, keyed by the
            # representative entry chosen offline
            eid = {r[0]: r[1] for r in cur.execute(
                "SELECT id,value FROM text_key_values "
                "WHERE key='representative_entry_id'")}
        mid = {r[0]: r[1] for r in cur.execute(
            "SELECT id,value FROM text_key_values WHERE key='material_id'")}

        # offline augmentation metadata (empty dicts for raw dbs)
        aug: dict[int, dict] = defaultdict(dict)
        q = ','.join('?' * len(_AUG_TEXT_KEYS))
        for key, value, rid in cur.execute(
            f'SELECT key,value,id FROM text_key_values WHERE key IN ({q})',
            _AUG_TEXT_KEYS,
        ):
            aug[rid][key] = value
        q = ','.join('?' * len(_AUG_NUM_KEYS))
        for key, value, rid in cur.execute(
            f'SELECT key,value,id FROM number_key_values WHERE key IN ({q})',
            _AUG_NUM_KEYS,
        ):
            if value is not None:
                aug[rid][key] = float(value)

        # kNN scalar summaries (both tables: knn_built/knn_descriptors/
        # knn_<desc>_1 are text, the similarities and counts are numeric).
        for table in ('text_key_values', 'number_key_values'):
            for key, value, rid in cur.execute(
                f"SELECT key,value,id FROM {table} "
                "WHERE key LIKE ? ESCAPE '/'", (_KNN_KEY_LIKE,),
            ):
                if value is not None:
                    aug[rid][key] = value

        structs, mid_to_entries = {}, defaultdict(list)
        for rid, nat, nums, pos, cell, pbc, blob in cur.execute(
            'SELECT id,natoms,numbers,positions,cell,pbc,data FROM systems'
        ):
            row_data = _decode_row_data(blob, logger=logger)
            e = eid.get(rid)
            if not e:
                continue
            Z = np.frombuffer(nums, np.int32).astype(int) if nums else np.array([], int)
            structs[e] = {
                'numbers': Z,
                'positions': np.frombuffer(pos, np.float64).reshape(-1, 3),  # Angstrom
                'cell': np.frombuffer(cell, np.float64).reshape(3, 3),        # Angstrom
                'pbc': (
                    [bool(pbc & (1 << i)) for i in range(3)] if isinstance(pbc, int)
                    else (np.frombuffer(pbc, bool).tolist() if pbc is not None
                          else [True, True, True])
                ),
                'natoms': int(nat),
                'material_id': mid.get(rid, ''),
                # key-value scalars first, then the decoded data blob, so the
                # richer list-valued entries (source_entry_ids, knn) win on the
                # (currently impossible) name clash.
                'augment': {**aug.get(rid, {}), **row_data},
            }
            m = mid.get(rid)
            if m:
                mid_to_entries[m].append(e)
        return structs, mid_to_entries
    except sqlite3.Error as exc:
        _warn_once(logger, 'dbread',
                   f'error reading {db_path} ({exc!r}); skipping.')
        return {}, defaultdict(list)
    finally:
        con.close()


# --------------------------------------------------------------------------- #
# representative-entry choice within a set of members
# --------------------------------------------------------------------------- #
def _structure_fingerprint(st, max_atoms=64, rmax=8.0, nbins=48):
    """Cheap, count-normalised RDF-style fingerprint (minimum-image) from coords."""
    pos = np.asarray(st['positions'], float)
    n = len(pos)
    if n == 0:
        return None
    if n > max_atoms:
        pos = pos[np.linspace(0, n - 1, max_atoms).astype(int)]
        n = len(pos)
    try:
        cell = np.asarray(st['cell'], float)
        frac = (np.linalg.inv(cell.T) @ pos.T).T
        df = frac[:, None, :] - frac[None, :, :]
        df -= np.round(df)  # minimum image
        dist = np.sqrt(((df @ cell) ** 2).sum(-1))
    except Exception:
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((d * d).sum(-1))
    dd = dist[np.triu_indices(n, k=1)]
    dd = dd[dd <= rmax]
    hist = np.histogram(dd, bins=nbins, range=(0.0, rmax))[0].astype(float)
    s = hist.sum()
    return hist / s if s else hist


def _medoid(ids, vectors):
    """entry_id whose summed L2 distance to the others is smallest."""
    F = np.vstack(vectors)
    sq = np.einsum('ij,ij->i', F, F)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * F @ F.T, 0.0))
    return ids[int(np.argmin(D.sum(axis=1)))]


def pick_representative(member_ids, structs, *, method='auto', feat_by_entry=None,
                        max_fp_atoms=64, max_members=512, logger=None):
    """Choose one representative entry_id from a set of members.

    method: 'auto'           -> feature-medoid if features given, else struct-medoid
            'feature-medoid'  -> medoid in a supplied feature space
            'struct-medoid'   -> medoid of coordinate structural fingerprints
            'median-volume'   -> entry with the median cell volume
            'first'           -> first member (deterministic, no computation)

    ``max_members`` caps the O(N^2) medoid step: above it, members are
    sub-sampled evenly (deterministic), mirroring the consensus cap. Only
    relevant for raw dbs -- augmented dbs have a single member per material.
    """
    member_ids = list(member_ids)
    if len(member_ids) == 1:
        return member_ids[0]
    if method == 'auto':
        method = 'feature-medoid' if feat_by_entry else 'struct-medoid'

    if method == 'first':
        return member_ids[0]

    if max_members and len(member_ids) > max_members:
        if logger is not None:
            logger.info('pick_representative: sampling members',
                        data=dict(n=len(member_ids), cap=max_members))
        step = max(1, len(member_ids) // max_members)
        member_ids = member_ids[::step][:max_members]

    if method == 'median-volume':
        vols = sorted((abs(float(np.linalg.det(structs[e]['cell']))), e)
                      for e in member_ids if e in structs)
        return vols[len(vols) // 2][1] if vols else member_ids[0]

    if method == 'feature-medoid':
        if not feat_by_entry:
            _warn_once(logger, 'nofeat',
                       'feature-medoid requested but no features available; '
                       'falling back to struct-medoid.')
        else:
            ids = [e for e in member_ids if e in feat_by_entry]
            if len(ids) >= 2:
                return _medoid(ids, [feat_by_entry[e] for e in ids])
            _warn_once(logger, 'featmiss',
                       'features missing for members; falling back to struct-medoid.')

    # struct-medoid (also the fallback path)
    try:
        ids, fps = [], []
        for e in member_ids:
            fp = _structure_fingerprint(structs[e], max_atoms=max_fp_atoms)
            if fp is not None:
                ids.append(e)
                fps.append(fp)
        if len(ids) >= 2:
            return _medoid(ids, fps)
    except Exception as exc:  # noqa: BLE001
        _warn_once(logger, 'medoidfail',
                   f'struct-medoid failed ({exc!r}); using median-volume.')
    return pick_representative(member_ids, structs, method='median-volume', logger=logger)


# --------------------------------------------------------------------------- #
# formula / composition helpers
# --------------------------------------------------------------------------- #
def counts_of(numbers) -> dict[str, int]:
    c = Counter(int(z) for z in numbers)
    return {elem_symbol(z): n for z, n in sorted(c.items())}


def _hill_order(symbols):
    syms = list(symbols)
    out = []
    for special in ('C', 'H'):
        if special in syms:
            out.append(special)
            syms.remove(special)
    return out + sorted(syms)


def formula_hill(counts):
    return ''.join(f"{s}{counts[s] if counts[s] > 1 else ''}" for s in _hill_order(counts))


def _reduced_counts(counts):
    g = math.gcd(*counts.values()) if counts else 1
    g = g or 1
    return {s: counts[s] // g for s in counts}


def formula_reduced(counts):
    r = _reduced_counts(counts)
    return ''.join(f"{s}{r[s] if r[s] > 1 else ''}" for s in _hill_order(r))


def formula_anonymous(counts):
    r = sorted(_reduced_counts(counts).values(), reverse=True)
    letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    return ''.join(f"{letters[i]}{n if n > 1 else ''}" for i, n in enumerate(r))


def elemental_composition(counts):
    total = sum(counts.values())
    masses = {s: elem_mass_amu(_sym_to_z(s)) for s in counts}
    tot_mass = sum((masses[s] or 0.0) * counts[s] for s in counts)
    out = []
    for s in _hill_order(counts):
        m_amu = masses[s]
        out.append({
            'element': s,
            'mass': (m_amu * AMU_KG) if m_amu is not None else None,
            'atomic_fraction': counts[s] / total if total else None,
            'mass_fraction': ((m_amu or 0.0) * counts[s] / tot_mass) if tot_mass else None,
        })
    return out


# --------------------------------------------------------------------------- #
# symmetry / topology engines (MatID preferred, spglib fallback)
# --------------------------------------------------------------------------- #
try:
    import spglib

    _HAVE_SPGLIB = True
except Exception:
    _HAVE_SPGLIB = False

try:
    from matid.symmetry.symmetryanalyzer import SymmetryAnalyzer  # matid >= 2

    _HAVE_MATID = True
except Exception:
    try:
        from matid import SymmetryAnalyzer  # older import path

        _HAVE_MATID = True
    except Exception:
        _HAVE_MATID = False

try:
    from nomad import atomutils as _nomad_atomutils

    _HAVE_NOMAD = True
except Exception:
    _HAVE_NOMAD = False

_CRYSTAL_SYSTEMS = [
    (2, 'triclinic'), (15, 'monoclinic'), (74, 'orthorhombic'), (142, 'tetragonal'),
    (167, 'trigonal'), (194, 'hexagonal'), (230, 'cubic'),
]
_FAMILY_LETTER = {'triclinic': 'a', 'monoclinic': 'm', 'orthorhombic': 'o',
                  'tetragonal': 't', 'trigonal': 'h', 'hexagonal': 'h', 'cubic': 'c'}
_CENTERING = {'P': 'P', 'I': 'I', 'F': 'F', 'R': 'R', 'A': 'S', 'B': 'S', 'C': 'S'}
_BRAVAIS_VALID = {'aP', 'mP', 'mS', 'oP', 'oS', 'oI', 'oF',
                  'tP', 'tI', 'hP', 'hR', 'cP', 'cI', 'cF'}


def _crystal_system(spg_number: int) -> str:
    for hi, name in _CRYSTAL_SYSTEMS:
        if spg_number <= hi:
            return name
    return 'unknown'


def _bravais(spg_symbol: str, crystal_system: str):
    raw = spg_symbol.strip()[0] if spg_symbol else 'P'
    code = _FAMILY_LETTER.get(crystal_system, 'a') + _CENTERING.get(raw, 'P')
    return code if code in _BRAVAIS_VALID else None


def _cell_params(lattice_ang):
    L = np.asarray(lattice_ang) * ANG_M
    a, b, c = (np.linalg.norm(v) for v in L)

    def ang(u, v):
        return math.acos(max(-1.0, min(1.0, np.dot(u, v) /
                                       (np.linalg.norm(u) * np.linalg.norm(v)))))

    return {
        'a': a, 'b': b, 'c': c,
        'alpha': ang(L[1], L[2]), 'beta': ang(L[0], L[2]), 'gamma': ang(L[0], L[1]),
        'volume': abs(float(np.linalg.det(L))),
    }


def _aflow_prototype(spg_number, conv_numbers, conv_wyckoff_letters, logger=None):
    blank = {'prototype_formula': None, 'prototype_aflow_id': None,
             'structure_name': None, 'strukturbericht_designation': None}
    if not _HAVE_NOMAD:
        return blank
    try:
        norm = _nomad_atomutils.get_normalized_wyckoff(
            np.asarray(conv_numbers, int),
            np.asarray(conv_wyckoff_letters, dtype=object))
        proto = _nomad_atomutils.search_aflow_prototype(int(spg_number), norm)
        if not proto:
            return blank
        g = proto.get
        return {
            'prototype_formula': g('Prototype') or g('prototype_formula'),
            'prototype_aflow_id': g('aflow_prototype_id') or g('aflow_prototype_name'),
            'structure_name': g('Notes') or g('structure_name') or g('prototype_name'),
            'strukturbericht_designation': (g('Strukturbericht_designation')
                                            or g('strukturbericht_designation')),
        }
    except Exception as exc:  # noqa: BLE001
        _warn_once(logger, 'protofail',
                   f'AFLOW prototype lookup failed ({exc!r}); prototype fields null.')
        return blank


def _structure_name_allowed():
    if not _HAVE_NOMAD:
        return None
    try:
        from nomad.datamodel.results import Symmetry as _Sym
        t = _Sym.structure_name.type
        for attr in ('_values', 'values'):
            v = getattr(t, attr, None)
            if isinstance(v, dict):
                return set(v.keys())
            if v:
                return set(v)
    except Exception:
        pass
    return None


_STRUCT_NAME_SET = ...  # lazily resolved


def _safe_structure_name(name, logger=None):
    global _STRUCT_NAME_SET
    if name is None:
        return None
    if _STRUCT_NAME_SET is ...:
        _STRUCT_NAME_SET = _structure_name_allowed()
    if _STRUCT_NAME_SET is None:
        return None
    return name if name in _STRUCT_NAME_SET else None


def _assemble(*, spg_no, intl, hall_number, hall_symbol, point_group,
              conv_num, conv_lat_ang, conv_cart_ang, wyckoff_sets,
              origin_shift, transformation_matrix, method, proto, logger=None):
    """Build (symmetry summary dict, topology[0], structure_name)."""
    csys = _crystal_system(spg_no)
    brav = _bravais(intl, csys)
    conv_num = [int(z) for z in conv_num]
    n_atoms = len(conv_num)
    counts = counts_of(conv_num)
    params = _cell_params(conv_lat_ang)
    tot_mass_kg = sum((elem_mass_amu(z) or 0.0) for z in conv_num) * AMU_KG
    struct_name = _safe_structure_name(proto.get('structure_name'), logger=logger)
    aflow_id = proto.get('prototype_aflow_id')

    sym_block = {
        'bravais_lattice': brav,
        'crystal_system': csys,
        'hall_number': (int(hall_number) if hall_number is not None else None),
        'hall_symbol': (str(hall_symbol) if hall_symbol is not None else None),
        'point_group': (str(point_group) if point_group is not None else None),
        'space_group_number': spg_no,
        'space_group_symbol': intl,
        'prototype_formula': proto.get('prototype_formula'),
        'prototype_aflow_id': aflow_id,
        'structure_name': struct_name,
        'strukturbericht_designation': proto.get('strukturbericht_designation'),
    }

    topo_sym = {
        'bravais_lattice': brav,
        'crystal_system': csys,
        'hall_number': sym_block['hall_number'],
        'hall_symbol': sym_block['hall_symbol'],
        'point_group': sym_block['point_group'],
        'space_group_number': spg_no,
        'space_group_symbol': intl,
        'symmetry_method': 'MatID' if method == 'matid' else method,
        'origin_shift': (np.asarray(origin_shift, float).tolist()
                         if origin_shift is not None else None),
        'transformation_matrix': (np.asarray(transformation_matrix, float).tolist()
                                  if transformation_matrix is not None else None),
        'prototype_label_aflow': aflow_id,
        'prototype_name': struct_name,
        'wyckoff_sets': wyckoff_sets,
    }

    topology0 = {
        'n_atoms': n_atoms,
        'bravais_lattice': brav,
        'pearson_symbol': (f'{brav}{n_atoms}' if brav else None),
        'cell': {
            **params,
            'atomic_density': (n_atoms / params['volume']) if params['volume'] else None,
            'mass_density': (tot_mass_kg / params['volume']) if params['volume'] else None,
        },
        'symmetry': topo_sym,
    }
    return sym_block, topology0, struct_name


def _spglib_origin_transform(numbers, positions_ang, cell_ang):
    if not _HAVE_SPGLIB:
        return None, None
    try:
        cell = np.asarray(cell_ang, float)
        frac = np.linalg.solve(cell.T, np.asarray(positions_ang, float).T).T % 1.0
        ds = spglib.get_symmetry_dataset((cell, frac, [int(z) for z in numbers]))
        get = (lambda k: getattr(ds, k)) if not isinstance(ds, dict) else (lambda k: ds[k])
        return (np.asarray(get('origin_shift'), float).tolist(),
                np.asarray(get('transformation_matrix'), float).tolist())
    except Exception:  # noqa: BLE001
        return None, None


def _via_matid(numbers, positions_ang, cell_ang, logger=None):
    from ase import Atoms
    cell = np.asarray(cell_ang, float)
    frac = np.linalg.solve(cell.T, np.asarray(positions_ang, float).T).T % 1.0
    atoms = Atoms(numbers=[int(z) for z in numbers], scaled_positions=frac,
                  cell=cell, pbc=True)
    sa = SymmetryAnalyzer(atoms)

    spg_no = int(sa.get_space_group_number())
    intl = str(sa.get_space_group_international_short())
    hall_number = getattr(sa, 'get_hall_number', lambda: None)()
    hall_symbol = getattr(sa, 'get_hall_symbol', lambda: None)()
    point_group = getattr(sa, 'get_point_group', lambda: None)()

    conv = sa.get_conventional_system()
    conv_num = list(conv.get_atomic_numbers())
    conv_lat = np.asarray(conv.get_cell())       # Angstrom
    conv_cart = np.asarray(conv.get_positions())  # Angstrom

    try:
        wyck_letters = list(sa.get_wyckoff_letters_conventional())
    except Exception:
        wyck_letters = [None] * len(conv_num)

    sets = []
    for ws in sa.get_wyckoff_sets_conventional():
        elem = getattr(ws, 'element', None)
        if isinstance(elem, (int, np.integer)):
            elem = elem_symbol(int(elem))
        sets.append({
            'wyckoff_letter': getattr(ws, 'wyckoff_letter', None),
            'indices': [int(i) for i in getattr(ws, 'indices', [])],
            'element': elem,
        })

    origin, transform = _spglib_origin_transform(numbers, positions_ang, cell_ang)
    proto = _aflow_prototype(spg_no, conv_num, wyck_letters, logger=logger)
    return _assemble(spg_no=spg_no, intl=intl, hall_number=hall_number,
                     hall_symbol=hall_symbol, point_group=point_group,
                     conv_num=conv_num, conv_lat_ang=conv_lat, conv_cart_ang=conv_cart,
                     wyckoff_sets=sets, origin_shift=origin,
                     transformation_matrix=transform, method='matid', proto=proto,
                     logger=logger)


def _via_spglib(numbers, positions_ang, cell_ang, logger=None):
    cell = np.asarray(cell_ang, float)
    frac = np.linalg.solve(cell.T, np.asarray(positions_ang, float).T).T % 1.0
    std = spglib.standardize_cell((cell, frac, [int(z) for z in numbers]),
                                  to_primitive=False, no_idealize=False)
    if std is None:
        return None, None, None
    std_lat, std_frac, std_num = std
    std_lat = np.asarray(std_lat, float)
    std_frac = np.asarray(std_frac, float)
    std_num = [int(z) for z in std_num]

    ds = spglib.get_symmetry_dataset((std_lat, std_frac, std_num))
    get = (lambda k: getattr(ds, k)) if not isinstance(ds, dict) else (lambda k: ds[k])
    spg_no = int(get('number'))
    intl = str(get('international'))

    wyck = list(get('wyckoffs'))
    sets, seen = [], {}
    for i, (w, z) in enumerate(zip(wyck, std_num)):
        key = (w, elem_symbol(z))
        if key not in seen:
            seen[key] = len(sets)
            sets.append({'wyckoff_letter': w, 'indices': [], 'element': elem_symbol(z)})
        sets[seen[key]]['indices'].append(i)

    origin, transform = _spglib_origin_transform(numbers, positions_ang, cell_ang)
    proto = _aflow_prototype(spg_no, std_num, wyck, logger=logger)
    return _assemble(spg_no=spg_no, intl=intl, hall_number=int(get('hall_number')),
                     hall_symbol=str(get('hall')), point_group=str(get('pointgroup')),
                     conv_num=std_num, conv_lat_ang=std_lat,
                     conv_cart_ang=(std_frac @ std_lat), wyckoff_sets=sets,
                     origin_shift=origin, transformation_matrix=transform,
                     method='spglib', proto=proto, logger=logger)


def symmetry_and_topology(numbers, positions_ang, cell_ang, engine='auto', logger=None):
    """Return ``(sym_block, topology0, structure_name)``.

    ``engine`` in {auto, matid, spglib}; 'auto' prefers MatID (NOMAD's engine)
    then spglib. Returns ``(None, None, None)`` if the chosen engine(s) are
    unavailable or fail (the parser then leaves the summary fields null).
    """
    want_matid = engine in ('auto', 'matid') and _HAVE_MATID
    want_spglib = engine in ('auto', 'spglib') and _HAVE_SPGLIB

    if engine in ('auto', 'matid') and not _HAVE_MATID:
        _warn_once(logger, 'matid',
                   'MatID not installed: '
                   + ('falling back to spglib.' if want_spglib
                      else 'spglib also unavailable -> symmetry fields null.'))
    if want_matid:
        try:
            return _via_matid(numbers, positions_ang, cell_ang, logger=logger)
        except Exception as exc:  # noqa: BLE001
            _warn_once(logger, 'matidfail',
                       f'MatID analysis failed ({exc!r}); '
                       + ('falling back to spglib.' if want_spglib
                          else 'symmetry fields null.'))
    if want_spglib:
        try:
            return _via_spglib(numbers, positions_ang, cell_ang, logger=logger)
        except Exception as exc:  # noqa: BLE001
            _warn_once(logger, 'spgfail',
                       f'spglib analysis failed ({exc!r}); symmetry fields null.')
    elif engine == 'spglib' and not _HAVE_SPGLIB:
        _warn_once(logger, 'spglib', 'spglib not installed: symmetry fields null.')
    return None, None, None


def space_group_number(numbers, positions_ang, cell_ang):
    """Fast space-group number for one structure (spglib if present, else None)."""
    if not _HAVE_SPGLIB:
        return None
    try:
        cell = np.asarray(cell_ang, float)
        frac = np.linalg.solve(cell.T, np.asarray(positions_ang, float).T).T % 1.0
        ds = spglib.get_symmetry_dataset((cell, frac, [int(z) for z in numbers]))
        get = (lambda k: getattr(ds, k)) if not isinstance(ds, dict) else (lambda k: ds[k])
        return int(get('number'))
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# representative_structure JSON (consumed by the schema's normalize)
# --------------------------------------------------------------------------- #
def representative_structure(st, engine='auto', logger=None):
    """Build the ``representative_structure`` JSON the schema expects:
    ``{lattice_vectors: 3x3 [Angstrom], atomic_positions: [{element, fractional}]}``.

    The structure is converted to its conventional cell before being emitted
    -- MatID preferred (same engine ``symmetry_and_topology`` uses), spglib
    as a fallback -- so what the schema's ``normalize`` turns into the
    displayed topology is the conventional cell, not whatever raw cell the
    source calculation happened to use. If both engines are unavailable or
    both fail, falls back to the raw cell unchanged (never raises).

    ``engine`` in {auto, matid, spglib}, same convention as
    ``symmetry_and_topology``.
    """
    numbers = st['numbers']
    cell = np.asarray(st['cell'], float)
    pos = np.asarray(st['positions'], float)
    frac0 = np.linalg.solve(cell.T, pos.T).T % 1.0

    conv_num, conv_lat, conv_cart = None, None, None
    want_matid = engine in ('auto', 'matid') and _HAVE_MATID
    want_spglib = engine in ('auto', 'spglib') and _HAVE_SPGLIB

    if want_matid:
        try:
            from ase import Atoms
            atoms = Atoms(numbers=[int(z) for z in numbers], scaled_positions=frac0,
                          cell=cell, pbc=True)
            conv = SymmetryAnalyzer(atoms).get_conventional_system()
            conv_num = list(conv.get_atomic_numbers())
            conv_lat = np.asarray(conv.get_cell(), float)
            conv_cart = np.asarray(conv.get_positions(), float)
        except Exception as exc:  # noqa: BLE001
            _warn_once(logger, 'repstruct_matidfail',
                       f'MatID conventional-cell conversion failed ({exc!r}); '
                       + ('falling back to spglib.' if want_spglib else 'using raw cell.'))

    if conv_num is None and want_spglib:
        try:
            std = spglib.standardize_cell(
                (cell, frac0, [int(z) for z in numbers]),
                to_primitive=False, no_idealize=False)
            if std is not None:
                std_lat, std_frac, std_num = std
                conv_lat = np.asarray(std_lat, float)
                conv_num = [int(z) for z in std_num]
                conv_cart = np.asarray(std_frac, float) @ conv_lat
        except Exception as exc:  # noqa: BLE001
            _warn_once(logger, 'repstruct_spglibfail',
                       f'spglib conventional-cell conversion failed ({exc!r}); '
                       'using raw cell.')

    if conv_num is not None:
        lattice = conv_lat
        frac = np.linalg.solve(lattice.T, conv_cart.T).T % 1.0
        out_numbers = conv_num
    else:
        lattice = cell
        frac = frac0
        out_numbers = numbers

    return {
        'lattice_vectors': lattice.tolist(),  # Angstrom, as the schema reads it
        'atomic_positions': [
            {'element': elem_symbol(int(z)), 'fractional': frac[i].tolist()}
            for i, z in enumerate(out_numbers)
        ],
    }
