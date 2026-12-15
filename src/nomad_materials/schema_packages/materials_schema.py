# nomad-materials/src/nomad_materials/schema_packages/materials_schema.py
"""Schema of the Materials entries. A MaterialsEntry keeps everything in its
own data section. The documented exceptions (ACTION_PLAN.md, Invariants):
normalize copies the data section's elements into
``results.material.elements`` (the Materials app's periodic-table filter;
NOMAD 2.0.1 does not index list-valued plugin quantities) and the resolved
structure into one topology node, ``results.material.topology[0]`` (NOMAD's
Material card: 3D viewer, Composition, Cell and Symmetry tabs, which read
only results). Never material_id, results.method or material-level symmetry
or formulas. Everything is computed by the pipeline; normalize only copies."""
import numpy as np
from nomad.datamodel.data import ArchiveSection, Schema
from nomad.datamodel.metainfo.plot import PlotSection
from nomad.metainfo import JSON, MEnum, Quantity, SchemaPackage, SubSection

m_package = SchemaPackage(name='nomad_materials.schema_packages.materials_schema')


class NearestNeighbors(ArchiveSection):
    """The k-nearest-neighbour table of a material, as aligned lists: row i
    of the table is element i of every list, most similar first.

    Lists rather than one repeated sub-section per row: NOMAD indexes every
    single-valued quantity of a data section in Elasticsearch (one search
    document per row and field), lists not at all. The table is read from the
    archive (entry page, ego graph), never searched; the searchable summary
    is the single values of Neighbourhood.

    Neighbours are computed by the materials pipeline
    (data_processing/materials_db/neighbours.py) over the representative
    structures of all materials, as the cosine similarity of MBTR descriptors.

    Note on what "nearest" means here: the default ``elem`` descriptor is
    element-resolved, so two structures whose element sets are *disjoint* have
    an inner product of exactly zero and can never appear in each other's
    lists, however similar their geometry -- diamond Si and zincblende GaAs
    never become neighbours. Sharing one element is enough to be eligible, so
    neighbours routinely cross composition; ``same_element_set`` records the
    stricter case where the element sets are identical.
    """

    rank = Quantity(
        type=np.int32, shape=['*'],
        description='Position in the neighbour list; 1 is the most similar.',
    )
    descriptor = Quantity(
        type=str, shape=['*'],
        description='Descriptor the neighbour list was computed with '
                    "('elem' = element-resolved MBTR).",
    )
    entry_id = Quantity(
        type=str, shape=['*'],
        description='Entry id of the neighbour representative structure.',
    )
    material_id = Quantity(
        type=str, shape=['*'],
        description='Material id of the neighbour (empty if unknown). Note this '
                    'is the id of the neighbouring MaterialsEntry, not of this one.',
    )
    similarity = Quantity(
        type=np.float64, shape=['*'],
        description='Cosine similarity to this material in descriptor space; '
                    '1 = identical descriptor, 0 = orthogonal (NaN if unknown).',
    )
    same_element_set = Quantity(
        type=bool, shape=['*'],
        description='Whether the neighbour has exactly the same set of '
                    'elements as this material.',
    )

    def rows(self) -> list[dict]:
        """The table as one dict per row (rank order as stored)."""
        return table_rows(self, ('rank', 'descriptor', 'entry_id', 'material_id',
                                 'similarity', 'same_element_set'))


class Coverage(ArchiveSection):
    """How many source entries the material has and which one represents it."""

    n_entries = Quantity(
        type=int,
        description='Number of source entries of this material in NOMAD (not '
                    'the number sampled).')
    representative_entry_id = Quantity(
        type=str, description='Entry id of the representative structure.')
    source_entry_ids = Quantity(
        type=str, shape=['*'],
        description='Entry ids of the sampled source entries.')


class ParentSymmetry(ArchiveSection):
    """Idealised symmetry at a loose tolerance (0.4 Å); identifies the parent
    structure of strained or slightly distorted variants."""

    space_group = Quantity(type=str, description='Space group symbol.')
    space_group_number = Quantity(type=int, description='Space group number.')
    crystal_system = Quantity(type=str, description='Crystal system.')


class RepresentativeSelection(ArchiveSection):
    """How the representative entry was selected within the population."""

    mode = Quantity(
        type=str,
        description='Selection method (e.g. cellpar-medoid, median-volume, '
                    'first).')
    dbscan_scope = Quantity(
        type=str,
        description='Scope of the DBSCAN clustering (e.g. "cluster", "all").')
    dbscan_eps = Quantity(
        type=float,
        description='Epsilon (neighbourhood radius) of the DBSCAN clustering; '
                    '0.0 = all entries identical, -1.0 = too few entries.')
    n_entries_clustered = Quantity(
        type=int,
        description='Number of entries used in the clustering after outlier '
                    'filtering.')
    mean_similarity = Quantity(
        type=float,
        description='Mean similarity of the representative to the other '
                    'entries of its DBSCAN cluster.')
    selected_at = Quantity(
        type=str,
        description='ISO8601 timestamp of when the representative was selected '
                    '(the material record was written).')
    n_entries_at_selection = Quantity(
        type=int,
        description='Number of entries of the material when the representative '
                    'was selected; compare with coverage.n_entries to detect '
                    'staleness.')


class Neighbourhood(ArchiveSection):
    """The k most similar materials. The single values are the searchable
    summary of the primary descriptor (``descriptor``); the table itself is
    ``nearest_neighbors`` (lists, not searchable)."""

    descriptor = Quantity(
        type=str,
        description="Descriptor the summary refers to (the primary one, "
                    "normally 'elem').")
    k = Quantity(type=int, description='k requested when the lists were built.')
    n_neighbors = Quantity(
        type=int,
        description='Neighbours found for the primary descriptor; below k '
                    'when too few candidates existed. Can exceed the rows of '
                    'nearest_neighbors when the max_neighbors cap is set.')
    metric = Quantity(type=str, description='Similarity metric (e.g. cosine).')
    built = Quantity(
        type=str,
        description='ISO8601 timestamp of the build in which this material\'s '
                    'neighbour list last changed (a rebuild that finds the same '
                    'list keeps it).')
    nearest_material_id = Quantity(
        type=str, description='Material id of the most similar neighbour.')
    nearest_entry_id = Quantity(
        type=str, description='Entry id of the most similar neighbour.')
    nearest_similarity = Quantity(
        type=float,
        description='Similarity to the most similar neighbour. Low values mean '
                    'this material has no close analogue in the set, even '
                    'though the list is always filled to k.')
    nearest_label = Quantity(
        type=str,
        description='Formula and space group of the most similar neighbour and '
                    'the similarity to it, e.g. "SiC (F-43m) · 0.971".')
    nearest_url = Quantity(
        type=str,
        description='Link to the materials entry of the closest material, '
                    'relative to the Materials app page ("materials/<entry_id>"); '
                    'read by the app\'s "Open closest material" row action.')
    mean_similarity = Quantity(
        type=float, description='Mean similarity over the stored neighbours.')
    chem_fraction = Quantity(
        type=float,
        description='Fraction of the neighbours with the identical element set.')
    same_elements = Quantity(
        type=str,
        description='How many neighbours have the identical element set, e.g. '
                    '"3/5" (chem_fraction as a count).')
    neighbor_ids = Quantity(
        type=str, shape=['*'],
        description='Material ids of all neighbours of the primary descriptor.')
    config = Quantity(
        type=JSON,
        description='Descriptor configuration the lists were built with (MBTR '
                    'geometry / grid / weighting / species), for '
                    'reproducibility.')
    nearest_neighbors = SubSection(
        sub_section=NearestNeighbors.m_def,
        description='The neighbour table, most similar first (aligned lists).')


class NeighbourhoodGraph(ArchiveSection):
    """Statistics of the whole neighbour graph (graph_stats.py): only from the
    full run over all materials, never from per-upload processing."""

    in_degree = Quantity(
        type=int,
        description='How many other materials list this one among their k '
                    'nearest neighbours.')
    has_mutual = Quantity(
        type=bool,
        description='At least one of the k nearest neighbours also lists this '
                    'material among its own k nearest.')
    uniqueness = Quantity(
        type=MEnum('unique', 'typical', 'representative'),
        description="'unique': no other material lists it (in-degree 0); "
                    "'representative': in-degree at or above the 95th "
                    "percentile of all in-degrees; 'typical': in between.")
    mean_similarity_percentile = Quantity(
        type=float,
        description='Share (0-100) of the other materials whose mean similarity '
                    'to their k nearest neighbours is strictly lower than this '
                    'one\'s.')
    list_built = Quantity(
        type=str,
        description='neighbourhood.built of the neighbour list these values were '
                    'computed with. When it differs from neighbourhood.built, '
                    'the list changed later and the values are stale until the '
                    'next full run.')


class MaterialsWyckoffSite(ArchiveSection):
    """One Wyckoff set of the representative conventional cell: one row of
    the entry page's "Wyckoff positions" table (GUI layout material.json, a
    table over a repeated sub-section). Rows, not lists as at
    NearestNeighbors: the GUI table needs them, and a cell has only a few
    sets, so the extra search documents are few.

    ``x``/``y``/``z`` are the free Wyckoff parameters and stay unset where
    symmetry fixes the site (the table shows "-"); ``coordinates`` and
    ``position`` give the site itself either way. Everything is in the
    setting MatID (spglib) standardises to, i.e. origin choice 1 for the
    space groups with two origin choices (diamond Si 8a: the orbit of
    0, 0, 0, not the 1/8, 1/8, 1/8 of origin choice 2).
    """

    label = Quantity(
        type=str, description='Multiplicity and Wyckoff letter, e.g. 8a.')
    wyckoff_letter = Quantity(type=str, description='Wyckoff letter.')
    element = Quantity(type=str, description='Element of the set.')
    multiplicity = Quantity(
        type=np.int32,
        description='Number of equivalent sites in the conventional cell.')
    site_symmetry = Quantity(
        type=str,
        description="Oriented site-symmetry symbol, e.g. 'm-3m' or '3m.'.")
    coordinates = Quantity(
        type=str,
        description="Representative coordinate triplet of the Wyckoff "
                    "position, e.g. '1/3, 2/3, z' or '0, 0, 0'.")
    x = Quantity(type=np.float64, description='Free parameter x (fractional).')
    y = Quantity(type=np.float64, description='Free parameter y (fractional).')
    z = Quantity(type=np.float64, description='Free parameter z (fractional).')
    position = Quantity(
        type=np.float64, shape=[3],
        description='Representative fractional position: ``coordinates`` '
                    'with the free parameters evaluated, wrapped into [0, 1).')
    indices = Quantity(
        type=np.int32, shape=['*'],
        description='Indices of the atoms of this set in the conventional cell.')


class ResolvedWyckoffSets(ArchiveSection):
    """The Wyckoff sets of the resolved conventional cell, as aligned lists:
    set i is element i of every list."""

    wyckoff_letter = Quantity(type=str, shape=['*'])
    element = Quantity(type=str, shape=['*'])
    indices = Quantity(
        type=np.int32, shape=['*'],
        description='Indices of the atoms in the conventional cell, set after '
                    'set: the first n_indices[0] belong to the first set, etc.')
    n_indices = Quantity(
        type=np.int32, shape=['*'],
        description='Number of atom indices of each set in ``indices``.')
    x = Quantity(type=np.float64, shape=['*'],
                 description='Free parameter x (fractional); NaN if fixed.')
    y = Quantity(type=np.float64, shape=['*'],
                 description='Free parameter y (fractional); NaN if fixed.')
    z = Quantity(type=np.float64, shape=['*'],
                 description='Free parameter z (fractional); NaN if fixed.')

    def rows(self) -> list[dict]:
        """One dict per Wyckoff set: wyckoff_letter, element, indices (list)
        and the free parameters x, y, z that are set."""
        return table_rows(self, ('wyckoff_letter', 'element', 'indices',
                                 'x', 'y', 'z'))


def table_rows(section, columns) -> list[dict]:
    """A section of aligned lists -> one dict per row. Unset lists, empty
    strings and NaN are left out of the row."""
    values = {c: section.m_get(c) for c in columns if c != 'indices'}
    if 'indices' in columns and section.n_indices is not None:
        flat = [int(i) for i in (section.indices if section.indices is not None
                                 else [])]
        bounds = np.cumsum([0] + [int(n) for n in section.n_indices])
        values['indices'] = [flat[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    n = max((len(v) for v in values.values() if v is not None), default=0)
    rows = []
    for i in range(n):
        row = {}
        for c, v in values.items():
            if v is None or i >= len(v):
                continue
            x = v[i]
            if hasattr(x, 'tolist'):
                x = x.tolist()
            if hasattr(x, 'magnitude'):
                x = x.magnitude
            if x is None or x == '' or (isinstance(x, float) and np.isnan(x)):
                continue
            if isinstance(x, list) and x and all(
                    isinstance(e, float) and np.isnan(e) for e in x):
                continue
            row[c] = x
        rows.append(row)
    return rows


def table_columns(rows, columns, fill) -> dict:
    """One dict per row -> aligned lists, for the columns any row has; a
    row without a value gets ``fill[column]``."""
    out = {}
    for c in columns:
        if any(r.get(c) is not None for r in rows):
            out[c] = [r[c] if r.get(c) is not None else fill[c] for r in rows]
    if 'indices' in out:          # ragged: flat, with the length of each set
        out['n_indices'] = [len(x) for x in out['indices']]
        out['indices'] = [int(i) for x in out['indices'] for i in x]
    return out


class ResolvedStructure(ArchiveSection):
    """The representative's conventional cell, symmetry and Wyckoff sets as
    the materials pipeline resolved them, all from one source
    (``structure_source``). Copied, never recomputed; normalize only checks
    them (``check_problems``)."""

    structure_source = Quantity(
        type=MEnum('archive', 'matid'),
        description="'archive': the conventional cell of results.material."
                    "topology of the representative entry; 'matid': all three "
                    'computed with MatID from its original structure.')
    lattice_vectors = Quantity(
        type=np.float64, shape=[3, 3], unit='meter',
        description='Lattice vectors of the conventional cell (rows).')
    labels = Quantity(type=str, shape=['*'], description='Element of every atom.')
    scaled_positions = Quantity(
        type=np.float64, shape=['*', 3],
        description='Fractional positions of the atoms in the conventional cell.')
    positions = Quantity(
        type=np.float64, shape=['*', 3], unit='meter',
        description='Cartesian positions of the atoms (scaled positions x '
                    'lattice vectors).')
    species = Quantity(
        type=np.int32, shape=['*'], description='Atomic number of every atom.')
    n_atoms = Quantity(type=np.int32, description='Number of atoms in the cell.')
    chemical_formula_hill = Quantity(
        type=str, description='Formula of the cell, Hill order, not reduced (Si8).')
    chemical_formula_iupac = Quantity(
        type=str, description='Reduced formula, IUPAC order (Si, SiC).')
    a = Quantity(type=np.float64, unit='meter', description='Cell length a.')
    b = Quantity(type=np.float64, unit='meter', description='Cell length b.')
    c = Quantity(type=np.float64, unit='meter', description='Cell length c.')
    alpha = Quantity(type=np.float64, unit='degree', description='Angle b-c.')
    beta = Quantity(type=np.float64, unit='degree', description='Angle a-c.')
    gamma = Quantity(type=np.float64, unit='degree', description='Angle a-b.')
    volume = Quantity(type=np.float64, unit='meter**3', description='Cell volume.')
    space_group_number = Quantity(type=np.int32)
    space_group_symbol = Quantity(type=str)
    crystal_system = Quantity(type=str)
    bravais_lattice = Quantity(type=str)
    point_group = Quantity(type=str)
    prototype_name = Quantity(type=str)
    prototype_label_aflow = Quantity(type=str)
    wyckoff_sets = SubSection(
        sub_section=ResolvedWyckoffSets.m_def,
        description='Wyckoff sets of the cell, as aligned lists.')
    check_problems = Quantity(
        type=str, shape=['*'],
        description='Why the structure failed the checks of normalize (space '
                    'group range, elements, Wyckoff coverage, composition); '
                    'empty when it passed.')


class MaterialsEntry(PlotSection, Schema):
    """One entry per material.

    As a PlotSection it has ``figures`` (PlotlyFigure, shown by the NOMAD GUI
    on the overview page and in the archive browser). The query parser adds
    the nearest-neighbour ego graph there
    (data_processing/materials_db/ego_graph.py). PlotSection.normalize only
    replaces figures when the section defines plotly annotations, which this
    one does not, so the stored figures are kept."""

    material_id = Quantity(type=str)
    formula = Quantity(
        type=str,
        description='Formula of the representative cell, Hill order (e.g. Si8, '
                    'C4Si4).',
    )
    reduced_formula = Quantity(
        type=str,
        description='Reduced formula, IUPAC order (e.g. Si, SiC), as NOMAD\'s '
                    'chemical_formula_iupac: the Materials app\'s formula column '
                    'and filter.',
    )
    name = Quantity(type=str)

    elements = Quantity(type=str, shape=['*'])
    n_elements = Quantity(type=int)

    coverage = SubSection(
        sub_section=Coverage.m_def,
        description='How many source entries the material has in NOMAD and '
                    'which one represents it.')

    # --- Structure identity ---
    prototype_label = Quantity(
        type=str,
        description='Structure prototype: NOMAD\'s name (e.g. diamond, rock salt) '
                    'if there is one, otherwise the AFLOW prototype label (e.g. '
                    'A_cF8_227_a). Matched on the idealised (parent) symmetry at '
                    '0.4 Å, i.e. parent space group and Wyckoff letters, so a '
                    'strained variant gets the prototype of its parent structure.',
    )
    pearson_symbol = Quantity(type=str, description='Pearson symbol, e.g. cF8, hP2.')
    crystal_system = Quantity(type=str)
    bravais_lattice = Quantity(type=str)
    space_group = Quantity(type=str)
    space_group_number = Quantity(type=int)
    parent_symmetry = SubSection(
        sub_section=ParentSymmetry.m_def,
        description='Idealised symmetry at a loose tolerance (0.4 Å).')
    representative_selection = SubSection(
        sub_section=RepresentativeSelection.m_def,
        description='How the representative entry was selected.')
    neighbourhood = SubSection(
        sub_section=Neighbourhood.m_def,
        description='The k most similar materials (kNN over the '
                    'representatives): summary and the neighbour table.')
    neighbourhood_graph = SubSection(
        sub_section=NeighbourhoodGraph.m_def,
        description='Statistics of the whole neighbour graph (full run over '
                    'all materials only).')

    representative_structure = Quantity(
        type=JSON, description='The representative structure as JSON (lattice '
                               'vectors and atomic positions).')

    resolved_structure = SubSection(
        sub_section=ResolvedStructure.m_def,
        description="The representative's resolved conventional cell, symmetry "
                    'and Wyckoff sets.')

    wyckoff_positions = SubSection(
        sub_section=MaterialsWyckoffSite.m_def, repeats=True,
        description='Wyckoff sets of the representative conventional cell, '
                    'one per row of the entry page\'s Wyckoff table.',
    )

    nomad_gui_url = Quantity(type=str)
    description = Quantity(
        type=str, description='Human-readable description of the material.'
    )

    def normalize(self, archive, logger):
        """Copies ``elements`` into ``results.material.elements`` and the
        resolved structure into ``results.material.topology[0]`` (the only
        values written outside this data section), and checks the resolved
        structure (problems into ``resolved_structure.check_problems``, one
        warning). No symmetry analysis, no geometry, no fetching."""
        super().normalize(archive, logger)
        copy_elements_to_results(self, archive)
        rs = self.resolved_structure
        if rs is None:
            return
        copy_topology_node(rs, archive, logger, elements=self.elements)
        problems = check_resolved_structure(rs, self.formula)
        rs.check_problems = problems or None
        if problems:
            logger.warning(f'{self.material_id}: resolved structure failed the '
                           'checks: ' + '; '.join(problems))


def copy_elements_to_results(entry: MaterialsEntry, archive) -> None:
    """results.material = Material(elements) and nothing else: for the
    periodic-table filter of the Materials app (ACTION_PLAN.md,
    Invariants). Without elements nothing is written."""
    from nomad.datamodel.results import Material, Results

    if not entry.elements:
        return
    if archive.results is None:
        archive.results = Results()
    archive.results.material = Material(elements=list(entry.elements))


TOPOLOGY_SYSTEM_ID = 'results/material/topology/0'
NODE_SYMMETRY_FIELDS = (
    'space_group_number', 'space_group_symbol', 'crystal_system', 'bravais_lattice',
    'point_group', 'prototype_name', 'prototype_label_aflow')
NODE_CELL_FIELDS = ('a', 'b', 'c', 'alpha', 'beta', 'gamma', 'volume')


def copy_topology_node(rs: ResolvedStructure, archive, logger, *,
                       elements=None) -> None:
    """ONE node results.material.topology[0] for NOMAD's Material card,
    copied from the resolved structure: atoms, symmetry, cell, formulas,
    n_atoms, and the entry's ``elements`` (the card's Composition tab).
    Nothing is computed. A value NOMAD's definition refuses (e.g. a
    prototype_name outside its enum) is left out with a warning. Without
    positions (entries built before) no node is written."""
    from nomad.datamodel.results import Cell, Material, Results, SymmetryNew, System

    if rs.positions is None or rs.lattice_vectors is None or not rs.labels:
        return
    atoms_cls = System.m_def.all_properties['atoms'].sub_section.section_cls
    node = System(system_id=TOPOLOGY_SYSTEM_ID, label='conventional cell',
                  structural_type='bulk')
    node.atoms = atoms_cls(
        positions=rs.positions, lattice_vectors=rs.lattice_vectors,
        periodic=[True, True, True], labels=list(rs.labels))
    if rs.species is not None:
        node.atoms.species = rs.species
    if elements:
        node.elements = list(elements)
    for name in ('chemical_formula_hill', 'chemical_formula_iupac', 'n_atoms'):
        _copy(rs, node, name, logger)
    symmetry = SymmetryNew()
    for name in NODE_SYMMETRY_FIELDS:
        _copy(rs, symmetry, name, logger)
    if symmetry.m_to_dict():
        node.symmetry = symmetry
    cell = Cell()
    for name in NODE_CELL_FIELDS:
        _copy(rs, cell, name, logger)
    if cell.m_to_dict():
        node.cell = cell
    if archive.results is None:
        archive.results = Results()
    if archive.results.material is None:
        archive.results.material = Material()
    archive.results.material.topology = [node]


def _copy(source, target, name, logger) -> None:
    """target.name = source.name if set; refused values left out (warning)."""
    value = getattr(source, name)
    if value is None:
        return
    try:
        setattr(target, name, value)
    except Exception as exc:  # noqa: BLE001 - any refusal of NOMAD's definition
        logger.warning(f'topology node: {name}={value!r} left out ({exc})')


def check_resolved_structure(rs: ResolvedStructure, formula) -> list[str]:
    """materials_db.structure_check on a ResolvedStructure section."""
    from nomad_materials.data_processing.materials_db.structure_check import (
        check_structure,
    )

    cell = (rs.lattice_vectors.to('angstrom').magnitude
            if rs.lattice_vectors is not None else None)
    sets = [{'wyckoff_letter': w.get('wyckoff_letter'), 'element': w.get('element'),
             'indices': list(w.get('indices') or [])}
            for w in (rs.wyckoff_sets.rows() if rs.wyckoff_sets else [])]
    return check_structure(rs.labels, cell, rs.space_group_number, sets, formula)


m_package.__init_metainfo__()
