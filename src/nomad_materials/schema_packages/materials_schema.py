# nomad-materials/src/nomad_materials/schema_packages/materials_schema.py
from nomad.atomutils import Formula
from nomad.datamodel.data import ArchiveSection, Schema
from nomad.datamodel.metainfo.plot import PlotSection
from nomad.datamodel.results import (
    Material,
    Relation,
    Results,
    SymmetryNew,
    System,
    WyckoffSet,
)
from nomad.metainfo import JSON, MEnum, Quantity, SchemaPackage, SubSection

import numpy as np
from ase import Atoms as ASEAtoms
from matid import SymmetryAnalyzer

from nomad.config import config
from nomad.normalizing.common import cell_from_ase_atoms, nomad_atoms_from_ase_atoms
from nomad.normalizing.topology import add_system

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


class MaterialsEntry(PlotSection, Schema):
    """One entry per material.

    As a PlotSection it has ``figures`` (PlotlyFigure, shown by the NOMAD GUI
    on the overview page and in the archive browser). The query parser adds
    the nearest-neighbour ego graph there
    (data_processing/materials_db/ego_graph.py). PlotSection.normalize only
    replaces figures when the section defines plotly annotations, which this
    one does not, so the stored figures are kept."""

    material_id = Quantity(type=str)
    formula = Quantity(type=str)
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
        super().normalize(archive, logger)

        if archive.results is None:
            archive.results = Results()

        if not archive.results.material:
            archive.results.material = Material()
            if self.formula:
                try:
                    Formula(self.formula).populate(archive.results.material)
                except Exception as e:
                    logger.warning('could not populate material from formula', exc_info=e)

        rs = self.representative_structure
        if not rs:
            return

        # --- build ASE atoms from the representative structure ---
        try:
            cell = np.array(rs['lattice_vectors'], dtype=float)            # Angstrom
            symbols = [a['element'] for a in rs['atomic_positions']]
            scaled = np.array(
                [a['fractional'] for a in rs['atomic_positions']], dtype=float
            )
            ase_atoms = ASEAtoms(
                symbols=symbols, scaled_positions=scaled, cell=cell, pbc=True
            )
        except Exception as e:
            logger.warning('could not build representative structure', exc_info=e)
            return

        conventional = System(
            method='matid',
            label='conventional cell',
            description='The representative conventional cell of the material.',
            system_relation=Relation(type='root'),
            n_atoms=len(ase_atoms),
            cell=cell_from_ase_atoms(ase_atoms),
        )
        # the atoms (lattice_vectors, positions in m; labels; periodic) are what
        # the GUI structure viewer shows. results.System only defines ``atoms``
        # when nomad-schema-plugin-run and -simulation-workflow are installed.
        if 'atoms' in System.m_def.all_properties:
            conventional.atoms = nomad_atoms_from_ase_atoms(ase_atoms)
        else:
            logger.warning(
                'results.material.topology has no atoms: install '
                'nomad-schema-plugin-run and nomad-schema-plugin-simulation-workflow '
                'for the structure viewer'
            )

        # --- register the node and derive its composition ---
        topology: dict[str, System] = {}
        add_system(conventional, topology)          # sets system_id, registers as root
        Formula(''.join(ase_atoms.get_chemical_symbols())).populate(
            conventional, descriptive_format='hill'
        )

        # These are not derived from atom positions, but the overview expects them:
        conventional.structural_type = 'bulk'
        conventional.dimensionality = '3D'
        if self.material_id:
            conventional.material_id = self.material_id

        # --- symmetry sub-section (SymmetryNew) ---
        try:
            # NOMAD's configured tolerance (normalize.symmetry_tolerance, 0.1 A),
            # as for NOMAD's own topology and the pipeline's MatID cells
            symm = SymmetryAnalyzer(
                ase_atoms, symmetry_tol=config.normalize.symmetry_tolerance
            )
            sym = SymmetryNew()
            sym.symmetry_method = 'MatID'
            sym.space_group_number = int(symm.get_space_group_number())
            sym.space_group_symbol = symm.get_space_group_international_short()
            sym.hall_number = int(symm.get_hall_number())
            sym.hall_symbol = symm.get_hall_symbol()
            sym.point_group = symm.get_point_group()
            sym.crystal_system = symm.get_crystal_system()
            sym.bravais_lattice = symm.get_bravais_lattice()
            try:
                sym.origin_shift = symm._get_spglib_origin_shift()
                sym.transformation_matrix = symm._get_spglib_transformation_matrix()
            except Exception:
                pass
            conventional.symmetry = sym
        except Exception as e:
            logger.warning('could not analyze symmetry', exc_info=e)

        archive.results.material.topology = list(topology.values())


m_package.__init_metainfo__()
