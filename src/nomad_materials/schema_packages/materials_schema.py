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
from nomad.datamodel.results import WyckoffSet
from nomad.metainfo import JSON, MEnum, Quantity, SchemaPackage, SubSection

m_package = SchemaPackage(name='nomad_materials.schema_packages.materials_schema')


class NearestNeighbor(ArchiveSection):
    """One row of the k-nearest-neighbour table of a material.

    Neighbours are computed by the materials parser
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
        type=int,
        description='Position in the neighbour list; 1 is the most similar.',
    )
    descriptor = Quantity(
        type=str,
        description='Descriptor the neighbour list was computed with '
                    "('elem' = element-resolved MBTR).",
    )
    entry_id = Quantity(
        type=str,
        description='Entry id of the neighbour representative structure.',
    )
    material_id = Quantity(
        type=str,
        description='Material id of the neighbour. Note this is the id of the '
                    'neighbouring MaterialsEntry, not of this one.',
    )
    similarity = Quantity(
        type=float,
        description='Cosine similarity to this material in descriptor space; '
                    '1 = identical descriptor, 0 = orthogonal.',
    )
    same_element_set = Quantity(
        type=bool,
        description='Whether the neighbour has exactly the same set of '
                    'elements as this material.',
    )


class MaterialsWyckoffSet(WyckoffSet):
    """One Wyckoff set of the representative conventional cell.

    ``x``/``y``/``z`` (inherited) are the free Wyckoff parameters and stay
    empty where symmetry fixes the site; ``coordinates`` and ``position``
    give the site itself either way. Everything is in the setting MatID
    (spglib) standardises to, i.e. origin choice 1 for the space groups with
    two origin choices (diamond Si 8a: the orbit of 0, 0, 0, not the
    1/8, 1/8, 1/8 of origin choice 2).
    """

    label = Quantity(
        type=str, description='Multiplicity and Wyckoff letter, e.g. 8a.')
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
    position = Quantity(
        type=np.float64, shape=[3],
        description='Representative fractional position: ``coordinates`` '
                    'with the free parameters evaluated, wrapped into [0, 1).')


class ResolvedWyckoffSet(ArchiveSection):
    """One Wyckoff set of the resolved conventional cell."""

    wyckoff_letter = Quantity(type=str)
    element = Quantity(type=str)
    indices = Quantity(
        type=np.int32, shape=['*'],
        description='Indices of the atoms of this set in the conventional cell.')
    x = Quantity(type=np.float64, description='Free parameter x (fractional).')
    y = Quantity(type=np.float64, description='Free parameter y (fractional).')
    z = Quantity(type=np.float64, description='Free parameter z (fractional).')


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
    hall_number = Quantity(type=np.int32)
    hall_symbol = Quantity(type=str)
    prototype_name = Quantity(type=str)
    prototype_label_aflow = Quantity(type=str)
    strukturbericht_designation = Quantity(type=str)
    wyckoff_sets = SubSection(sub_section=ResolvedWyckoffSet.m_def, repeats=True)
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

    # --- Data coverage / provenance ---
    n_entries = Quantity(
        type=int, description='Number of source entries in this material bucket.'
    )
    n_unique_authors = Quantity(type=int)
    n_unique_uploads = Quantity(type=int)
    n_unique_codes = Quantity(type=int)
    first_upload_time = Quantity(
        type=str,
        description='ISO8601 timestamp of earliest upload (string for simplicity).',
    )
    last_upload_time = Quantity(
        type=str,
        description='ISO8601 timestamp of latest upload (string for simplicity).',
    )

    source_entry_ids = Quantity(type=str, shape=['*'])
    representative_entry_id = Quantity(type=str)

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
    parent_space_group = Quantity(
        type=str,
        description='Idealised symmetry at a loose tolerance (0.4 Å); identifies '
                    'the parent structure of strained or slightly distorted '
                    'variants. Space group symbol.',
    )
    parent_space_group_number = Quantity(
        type=int,
        description='Idealised symmetry at a loose tolerance (0.4 Å); identifies '
                    'the parent structure of strained or slightly distorted '
                    'variants. Space group number.',
    )
    parent_crystal_system = Quantity(
        type=str,
        description='Idealised symmetry at a loose tolerance (0.4 Å); identifies '
                    'the parent structure of strained or slightly distorted '
                    'variants. Crystal system.',
    )

    # --- Key properties (store distribution summaries, not only means) ---
    # NOTE: not yet populated by the parser; kept as the planned
    # target quantities and deliberately not exposed in the app until filled.
    band_gap_mean = Quantity(type=float)
    band_gap_median = Quantity(type=float)
    band_gap_iqr = Quantity(type=float)
    band_gap_min = Quantity(type=float)
    band_gap_max = Quantity(type=float)
    metal_fraction = Quantity(
        type=float, description='Fraction of entries classified as metallic (gap ~ 0).'
    )

    # --- Representative selection / filtering ---
    representative_mode = Quantity(
        type=str,
        description='How the representative entry was selected within the '
                    'population (e.g. cellpar-medoid, median-volume, first).',
    )
    dbscan_scope = Quantity(
        type=str,
        description='Scope of the DBSCAN clustering used for representative '
                    'selection (e.g. "cluster", "all").',
    )
    n_entries_clustered = Quantity(
        type=int,
        description='Number of entries actually used in the DBSCAN clustering '
                    'step after outlier filtering.',
    )
    rep_mean_similarity = Quantity(
        type=float,
        description='Mean similarity of the representative to other entries '
                    'in its DBSCAN cluster.',
    )
    dbscan_eps = Quantity(
        type=float,
        description='Epsilon (neighbourhood radius) used in the DBSCAN '
                    'clustering step.',
    )
    augmented_at = Quantity(
        type=str,
        description='ISO8601 timestamp of when the representative was '
                    'selected (the material record was written).',
    )
    source_n_entries_at_augment = Quantity(
        type=int,
        description='Number of entries of the material when the representative '
                    'was selected; compare against n_entries to detect staleness.',
    )
    is_scan_type = Quantity(
        type=bool,
        description='Whether the population looks like a parameter/lattice scan '
                    '(broad volume distribution) rather than a set of '
                    'independently relaxed structures.',
    )
    n_entries_after_filter = Quantity(
        type=int,
        description='Number of source entries remaining after representative '
                    'filtering (defaults to n_entries when no filtering is applied).',
    )
    n_dense_bins = Quantity(
        type=int,
        description='Number of dense bins identified during the representative '
                    'filtering step.',
    )

    # --- Nearest neighbours (kNN over the representatives) ---
    # The neighbour table itself is a repeating sub-section, which means its
    # fields are non-scalar and cannot be used for faceting in the app. The
    # summary scalars below are the facetable projection of it, and describe
    # the primary descriptor named by knn_descriptor.
    knn_descriptor = Quantity(
        type=str,
        description='Descriptor the summary quantities below refer to '
                    "(the primary one, normally 'elem').",
    )
    knn_k = Quantity(
        type=int, description='k requested when the neighbour lists were built.'
    )
    knn_n_neighbors = Quantity(
        type=int,
        description='Neighbours found for the primary descriptor; below knn_k '
                    'when too few candidates existed. This counts every '
                    'neighbour found, so it can exceed the number of rows in '
                    'nearest_neighbors when the parser max_neighbors cap is set.',
    )
    knn_built = Quantity(
        type=str,
        description='ISO8601 timestamp of when the neighbour lists were built.',
    )
    knn_metric = Quantity(
        type=str, description='Similarity metric used (e.g. cosine).'
    )
    knn_nearest_entry_id = Quantity(
        type=str, description='Entry id of the single most similar neighbour.'
    )
    knn_nearest_similarity = Quantity(
        type=float,
        description='Similarity to the most similar neighbour. Low values mean '
                    'this material has no close analogue in the set, even '
                    'though the list is always filled to k.',
    )
    knn_mean_similarity = Quantity(
        type=float,
        description='Mean similarity over the stored neighbours.',
    )
    knn_chem_fraction = Quantity(
        type=float,
        description='Fraction of the stored neighbours sharing the identical '
                    'element set.',
    )
    knn_nearest_material_id = Quantity(
        type=str, description='Material id of the single most similar neighbour.'
    )
    knn_nearest_label = Quantity(
        type=str,
        description='Formula and space group of the most similar neighbour and '
                    'the similarity to it, e.g. "SiC (F-43m) · 0.971".',
    )
    knn_nearest_url = Quantity(
        type=str,
        description='Link to the materials entry of the closest material, '
                    'relative to the Materials app page ("materials/<entry_id>"); '
                    'read by the app\'s "Open closest material" row action.',
    )
    knn_same_elements = Quantity(
        type=str,
        description='How many of the neighbours have the identical element '
                    'set, e.g. "3/5" (knn_chem_fraction as a count).',
    )
    # statistics of the whole neighbour graph (graph_stats.py): only from the
    # full run over all materials, never from per-upload processing
    knn_in_degree = Quantity(
        type=int,
        description='How many other materials list this one among their k '
                    'nearest neighbours (full run over all materials, see '
                    'knn_graph_built).',
    )
    knn_has_mutual = Quantity(
        type=bool,
        description='At least one of the k nearest neighbours also lists this '
                    'material among its own k nearest.',
    )
    knn_uniqueness = Quantity(
        type=MEnum('unique', 'typical', 'representative'),
        description="'unique': no other material lists it (in-degree 0); "
                    "'representative': in-degree at or above the 95th "
                    "percentile of all in-degrees; 'typical': in between.",
    )
    knn_mean_similarity_percentile = Quantity(
        type=float,
        description='Share (0-100) of the other materials whose mean similarity '
                    'to their k nearest neighbours is strictly lower than this '
                    'one\'s (full run over all materials, see knn_graph_built).',
    )
    knn_graph_built = Quantity(
        type=str,
        description='Build (timestamp) of the neighbour lists the in-degree, '
                    'mutual and uniqueness values come from. Differs from '
                    'knn_built when this entry\'s neighbour list was rebuilt '
                    'later: the values are then stale until the next full run.',
    )
    knn_neighbor_ids = Quantity(
        type=str,
        shape=['*'],
        description='Material ids of all neighbours of the primary descriptor '
                    '(read by the GUI\'s "Show similar materials" link; a list, '
                    'so it cannot be an app filter).',
    )
    knn_config = Quantity(
        type=JSON,
        description='Descriptor configuration the neighbour lists were built '
                    'with (MBTR geometry / grid / weighting / species). Kept '
                    'so the lists stay reproducible.',
    )
    nearest_neighbors = SubSection(
        sub_section=NearestNeighbor.m_def,
        repeats=True,
        description='k most similar materials, most similar first.',
    )

    representative_structure = Quantity(
        type=JSON, description='Arbitrary JSON describing a representative structure'
    )

    resolved_structure = SubSection(
        sub_section=ResolvedStructure.m_def,
        description="The representative's resolved conventional cell, symmetry "
                    'and Wyckoff sets.')

    # Wyckoff sets of the representative conventional cell.
    wyckoff_positions = SubSection(
        sub_section=MaterialsWyckoffSet.m_def,
        repeats=True,
        description='Wyckoff sets of the representative conventional cell.',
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
        copy_topology_node(rs, archive, logger)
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
    'point_group', 'hall_number', 'hall_symbol', 'prototype_name',
    'prototype_label_aflow', 'strukturbericht_designation')
NODE_CELL_FIELDS = ('a', 'b', 'c', 'alpha', 'beta', 'gamma', 'volume')


def copy_topology_node(rs: ResolvedStructure, archive, logger) -> None:
    """ONE node results.material.topology[0] for NOMAD's Material card,
    copied from the resolved structure: atoms, symmetry, cell, formulas,
    n_atoms. Nothing is computed. A value NOMAD's definition refuses (e.g. a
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
    sets = [{'wyckoff_letter': w.wyckoff_letter, 'element': w.element,
             'indices': list(w.indices) if w.indices is not None else []}
            for w in rs.wyckoff_sets]
    return check_structure(rs.labels, cell, rs.space_group_number, sets, formula)


m_package.__init_metainfo__()
