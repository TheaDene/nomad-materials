# nomad-materials/src/nomad_materials/parsers/_builder.py
"""
Reusable analysis core for the materials parser (parsers/materials_parser.py).

This is a refactor of the original stand-alone ``build_archives.py`` script.
Everything related to the command line, DBSCAN-label loading and writing
``*.archive.json`` files has been removed; what is left are the pure, importable
helpers the parser needs:

  * element data (ase.data, with a small built-in fallback)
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
import re
from collections import Counter
from fractions import Fraction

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


def elem_mass_amu(z: int):
    if _HAVE_ASE:
        return float(_ASE_MASS[z])
    if z in _FALLBACK:
        return _FALLBACK[z][2]
    return None


_SYM_TO_Z = None


def _sym_to_z(sym: str) -> int:
    global _SYM_TO_Z  # noqa: PLW0603 - lazily filled module cache
    if _SYM_TO_Z is None:
        if _HAVE_ASE:
            _SYM_TO_Z = {s: i for i, s in enumerate(_ASE_SYM)}
        else:
            _SYM_TO_Z = {v[0]: k for k, v in _FALLBACK.items()}
    return _SYM_TO_Z.get(sym, 0)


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
    return ''.join(f"{s}{counts[s] if counts[s] > 1 else ''}"
                   for s in _hill_order(counts))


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

# MatID symmetry tolerances (Angstrom). NOMAD analyses each entry with MatID
# at normalize.symmetry_tolerance (0.1) and hashes that space group and its
# Wyckoff sets into the material_id, i.e. this is the tolerance the materials
# are grouped by. The displayed symmetry, conventional cell, Wyckoff sets and
# formula use it too, so they describe the material NOMAD grouped. MatID's own
# default (0.4) is loose enough to idealise strained or slightly distorted
# variants (e.g. diamond Si compressed along [111], R-3m at 0.1) to their
# parent structure (Fd-3m); it is only used for the parent_* symmetry.
SYMMETRY_TOL = 0.1
PARENT_SYMMETRY_TOL = 0.4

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


_NO_PROTOTYPE = {'prototype_formula': None, 'prototype_aflow_id': None,
                 'structure_name': None, 'strukturbericht_designation': None}


def _aflow_prototype(spg_number, conv_numbers, conv_wyckoff_letters, logger=None):
    """AFLOW prototype of a conventional cell, matched on space group and
    Wyckoff letters only (not geometry). ``structure_name`` is NOMAD's name
    for the library's notes (results.structure_name_map, e.g. 'Diamond (A4)
    Structure' -> 'diamond'), as NOMAD's topology normalizer does."""
    blank = dict(_NO_PROTOTYPE)
    if not _HAVE_NOMAD:
        return blank
    try:
        norm = _nomad_atomutils.get_normalized_wyckoff(
            np.asarray(conv_numbers, int),
            np.asarray(conv_wyckoff_letters, dtype=object))
        proto = _nomad_atomutils.search_aflow_prototype(int(spg_number), norm)
        if not proto:
            return blank
        from nomad.datamodel.results import structure_name_map

        g = proto.get
        return {
            'prototype_formula': g('Prototype') or g('prototype_formula'),
            'prototype_aflow_id': g('aflow_prototype_id') or g('aflow_prototype_name'),
            'structure_name': structure_name_map.get(g('Notes')),
            'strukturbericht_designation': (g('Strukturbericht Designation')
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
        # nomad 2.x metainfo Enum: _unique_values
        for attr in ('_unique_values', '_values', 'values'):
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
    global _STRUCT_NAME_SET  # noqa: PLW0603 - lazily filled module cache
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

    volume = params['volume']
    topology0 = {
        'n_atoms': n_atoms,
        'bravais_lattice': brav,
        'pearson_symbol': (f'{brav}{n_atoms}' if brav else None),
        'cell': {
            **params,
            'atomic_density': (n_atoms / volume) if volume else None,
            'mass_density': (tot_mass_kg / volume) if volume else None,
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
        get = ((lambda k: getattr(ds, k)) if not isinstance(ds, dict)
               else (lambda k: ds[k]))
        return (np.asarray(get('origin_shift'), float).tolist(),
                np.asarray(get('transformation_matrix'), float).tolist())
    except Exception:  # noqa: BLE001
        return None, None


_COORD_TERM = re.compile(r'([+-]?)(\d+(?:/\d+)?)?([xyz]?)')


def _evaluate_coordinate(expression, free) -> float:
    """Value of one Wyckoff coordinate such as '-x+1/2', '2x', 'x-y' or '1/4',
    with the free parameters in ``free`` ({'x': .., ...}). A small linear
    parser, no eval(); raises ValueError on anything else or on a missing
    parameter."""
    text = str(expression).replace(' ', '')
    terms = re.findall(r'[+-]?[^+-]+', text)
    if not text or ''.join(terms) != text:
        raise ValueError(f'malformed coordinate {expression!r}')
    total = Fraction(0)
    for term in terms:
        match = _COORD_TERM.fullmatch(term)
        if match is None or not (match[2] or match[3]):
            raise ValueError(f'malformed term {term!r} in {expression!r}')
        sign, number, var = match.groups()
        value = Fraction(number) if number else Fraction(1)
        if var:
            if free.get(var) is None:
                raise ValueError(f'free parameter {var} missing for {expression!r}')
            value *= Fraction(free[var])
        total += -value if sign == '-' else value
    return float(total)


def _site_symmetry_symbols(lattice, frac, numbers, symprec):
    """Per-atom (site-symmetry symbol, Wyckoff letter) of the conventional cell
    from spglib, or None if spglib is unavailable or fails. The letter lets
    the caller check that spglib uses the same setting as MatID."""
    if not _HAVE_SPGLIB:
        return None
    try:
        ds = spglib.get_symmetry_dataset(
            (np.asarray(lattice, float), np.asarray(frac, float),
             [int(z) for z in numbers]), symprec=symprec)
        if isinstance(ds, dict):
            symbols, letters = ds['site_symmetry_symbols'], ds['wyckoffs']
        else:
            symbols, letters = ds.site_symmetry_symbols, ds.wyckoffs
        return [(str(s), str(w)) for s, w in zip(symbols, letters)]
    except Exception:  # noqa: BLE001
        return None


def _check_wyckoff_sets(sets, conv_frac, spg_no, logger=None, tol=1e-3):
    """Warn (never raise) when the Wyckoff sets do not describe the cell: the
    multiplicities must add up to its atom count, and each set's ``position``
    must be, modulo lattice translations, the position of one of its atoms."""
    if logger is None:
        return
    total = sum(ws.get('multiplicity') or 0 for ws in sets)
    if total != len(conv_frac):
        logger.warning('Wyckoff multiplicities do not add up to the atom count',
                       data=dict(space_group=spg_no, sum_multiplicities=total,
                                 n_atoms=len(conv_frac)))
    for ws in sets:
        if ws.get('position') is None:
            continue
        diff = conv_frac[ws['indices']] - np.asarray(ws['position'])
        diff -= np.round(diff)
        if not len(diff) or np.abs(diff).max(axis=1).min() > tol:
            logger.warning('Wyckoff position matches no atom of its set',
                           data=dict(space_group=spg_no,
                                     wyckoff_letter=ws.get('wyckoff_letter'),
                                     element=ws.get('element'),
                                     position=ws['position']))


def _via_matid(numbers, positions_ang, cell_ang, logger=None):
    from ase import Atoms
    cell = np.asarray(cell_ang, float)
    frac = np.linalg.solve(cell.T, np.asarray(positions_ang, float).T).T % 1.0
    atoms = Atoms(numbers=[int(z) for z in numbers], scaled_positions=frac,
                  cell=cell, pbc=True)
    sa = SymmetryAnalyzer(atoms, symmetry_tol=SYMMETRY_TOL)

    spg_no = int(sa.get_space_group_number())
    intl = str(sa.get_space_group_international_short())
    hall_number = getattr(sa, 'get_hall_number', lambda: None)()
    hall_symbol = getattr(sa, 'get_hall_symbol', lambda: None)()
    point_group = getattr(sa, 'get_point_group', lambda: None)()

    conv = sa.get_conventional_system()
    conv_num = list(conv.get_atomic_numbers())
    conv_lat = np.asarray(conv.get_cell())       # Angstrom
    conv_cart = np.asarray(conv.get_positions())  # Angstrom

    conv_frac = np.asarray(conv.get_scaled_positions(), float)
    site_symmetry = _site_symmetry_symbols(conv_lat, conv_frac, conv_num,
                                           symprec=sa.symmetry_tol)

    sets = []
    for ws in sa.get_wyckoff_sets_conventional():
        elem = getattr(ws, 'element', None)
        if isinstance(elem, (int, np.integer)):
            elem = elem_symbol(int(elem))
        letter = getattr(ws, 'wyckoff_letter', None)
        indices = [int(i) for i in getattr(ws, 'indices', [])]
        entry = {'wyckoff_letter': letter, 'indices': indices, 'element': elem}
        # free Wyckoff parameters (fractional, conventional cell): only set
        # where the site has one (diamond Si 8a has none, Si 4f in
        # P6_3/mmc has z)
        free = {}
        for name in ('x', 'y', 'z'):
            value = getattr(ws, name, None)
            if value is not None:
                free[name] = entry[name] = round(float(value), 8)
        if getattr(ws, 'multiplicity', None) is not None:
            entry['multiplicity'] = int(ws.multiplicity)
        # representative coordinate triplet of MatID's Wyckoff table, in the
        # setting MatID (spglib) standardises to, e.g. ['1/3', '2/3', 'z']
        template = getattr(ws, 'representative', None)
        if template:
            entry['coordinates'] = ', '.join(str(c).replace(' ', '') for c in template)
            try:
                entry['position'] = [
                    round(_evaluate_coordinate(c, free) % 1.0, 8) for c in template]
            except ValueError as exc:
                if logger is not None:
                    logger.warning('could not evaluate Wyckoff coordinates',
                                   data=dict(space_group=spg_no, wyckoff_letter=letter,
                                             coordinates=entry['coordinates'],
                                             error=str(exc)))
        if site_symmetry is not None and indices:
            symbol_letter = site_symmetry[indices[0]]
            if symbol_letter[1] == letter:
                entry['site_symmetry'] = symbol_letter[0]
        sets.append(entry)

    _check_wyckoff_sets(sets, conv_frac, spg_no, logger=logger)

    origin, transform = _spglib_origin_transform(numbers, positions_ang, cell_ang)
    # The prototype is matched on the parent (0.4 A) symmetry: on the 0.1 A
    # cell a strained variant takes the prototype of whatever shares its
    # space group and Wyckoff letters (diamond Si strained to I4_1/amd 4a
    # would be beta-Sn, A5). The 0.1 A topology therefore gets none.
    parent = SymmetryAnalyzer(atoms, symmetry_tol=PARENT_SYMMETRY_TOL)
    parent_no = int(parent.get_space_group_number())
    proto = _aflow_prototype(
        parent_no, list(parent.get_conventional_system().get_atomic_numbers()),
        list(parent.get_wyckoff_letters_conventional()), logger=logger)
    sym_block, topology0, _ = _assemble(
        spg_no=spg_no, intl=intl, hall_number=hall_number,
        hall_symbol=hall_symbol, point_group=point_group,
        conv_num=conv_num, conv_lat_ang=conv_lat, conv_cart_ang=conv_cart,
        wyckoff_sets=sets, origin_shift=origin,
        transformation_matrix=transform, method='matid', proto=_NO_PROTOTYPE,
        logger=logger)
    struct_name = _safe_structure_name(proto['structure_name'], logger=logger)
    sym_block.update(
        parent_space_group_number=parent_no,
        parent_space_group_symbol=str(parent.get_space_group_international_short()),
        parent_crystal_system=_crystal_system(parent_no),
        prototype_formula=proto['prototype_formula'],
        prototype_aflow_id=proto['prototype_aflow_id'],
        structure_name=struct_name,
        strukturbericht_designation=proto['strukturbericht_designation'])
    return sym_block, topology0, struct_name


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
        get = ((lambda k: getattr(ds, k)) if not isinstance(ds, dict)
               else (lambda k: ds[k]))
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
            conv = SymmetryAnalyzer(
                atoms, symmetry_tol=SYMMETRY_TOL).get_conventional_system()
            conv_num = list(conv.get_atomic_numbers())
            conv_lat = np.asarray(conv.get_cell(), float)
            conv_cart = np.asarray(conv.get_positions(), float)
        except Exception as exc:  # noqa: BLE001
            _warn_once(logger, 'repstruct_matidfail',
                       f'MatID conventional-cell conversion failed ({exc!r}); '
                       + ('falling back to spglib.' if want_spglib
                          else 'using raw cell.'))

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
