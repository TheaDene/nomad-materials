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
from nomad.metainfo import JSON, Quantity, SchemaPackage, SubSection

import numpy as np
from ase import Atoms as ASEAtoms
from matid import SymmetryAnalyzer

from nomad.config import config
from nomad.normalizing.common import cell_from_ase_atoms, nomad_atoms_from_ase_atoms
from nomad.normalizing.topology import add_system

m_package = SchemaPackage(name='nomad_materials.schema_packages.materials_schema')


class NearestNeighbor(ArchiveSection):
    """One row of the k-nearest-neighbour table of a material.

    Neighbours are computed offline (add_knn_to_db.py) over the representative
    structures, as the cosine similarity of MBTR descriptors.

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
                    "('elem' = element-resolved MBTR, 'blind' = pooled over "
                    "element tuples, '<desc>_samechem' = restricted to the "
                    'identical element set).',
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
        type=str, description='Human-readable prototype label, e.g. diamond, rock salt.'
    )
    pearson_symbol = Quantity(type=str, description='Pearson symbol, e.g. cF8, hP2.')
    crystal_system = Quantity(type=str)
    bravais_lattice = Quantity(type=str)
    space_group = Quantity(type=str)
    space_group_number = Quantity(type=int)

    # --- Key properties (store distribution summaries, not only means) ---
    # NOTE: not yet populated by the parser/augment step; kept as the planned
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
                    'selected / the db row was last written.',
    )
    source_n_entries_at_augment = Quantity(
        type=int,
        description='Population size recorded at augmentation time; compare '
                    'against n_entries to detect staleness.',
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

    # --- Nearest neighbours (offline kNN over the representatives) ---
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
                    'when too few candidates existed. This counts what was '
                    'computed offline, so it can exceed the number of rows in '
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

    # Wyckoff positions of the representative conventional cell.
    wyckoff_positions = SubSection(
        sub_section=WyckoffSet.m_def,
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
