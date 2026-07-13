# nomad-materials/src/nomad_materials/schema_packages/materials_schema.py
from nomad.atomutils import Formula
from nomad.datamodel.data import ArchiveSection, Schema
from nomad.datamodel.results import Material, System, Relation, SymmetryNew
from nomad.metainfo import JSON, Quantity, SchemaPackage, SubSection

import numpy as np
from ase import Atoms as ASEAtoms
from matid import SymmetryAnalyzer

from nomad.normalizing.common import nomad_atoms_from_ase_atoms
from nomad.normalizing.topology import add_system, add_system_info

m_package = SchemaPackage(name='nomad_materials.schema_packages.materials_schema')


class Materials(ArchiveSection):
    material_key = Quantity(type=str)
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
    crystal_system_most_common = Quantity(type=str)
    bravais_lattice_most_common = Quantity(type=str)
    space_group_most_common = Quantity(type=str)
    space_group_number_most_common = Quantity(type=int)

    # --- Consensus / ambiguity ---
    dominant_prototype_fraction = Quantity(
        type=float, description='Fraction of entries belonging to dominant prototype.'
    )
    n_prototypes = Quantity(
        type=int, description='Number of prototype clusters observed for this material.'
    )
    prototype_counts = Quantity(
        type=JSON,
        description='Optional JSON: list/dict of prototype->count or SG->count.',
    )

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

    representative_structure = Quantity(
        type=JSON, description='Arbitrary JSON describing a representative structure'
    )

    nomad_gui_url = Quantity(type=str)
    description = Quantity(
        type=str, description='Human-readable description of the material.'
    )


class Entry(ArchiveSection):
    entry_id = Quantity(
        type=str, description='The unique identifier of the NOMAD entry.'
    )


class MaterialsEntry(Schema):
    """Top-level entry type that wraps the Materials."""

    materials = SubSection(sub_section=Materials, repeats=False)
    entries = SubSection(sub_section=Entry, repeats=True)

    def normalize(self, archive, logger):
        super().normalize(archive, logger)

        # A MaterialsEntry without a populated materials section (should not
        # happen via the parser, but is possible for hand-made archives) is
        # simply left alone.
        if not self.materials:
            return

        if not archive.results.material:
            archive.results.material = Material()
            try:
                Formula(self.materials.formula).populate(archive.results.material)
            except Exception as e:
                logger.warning('could not populate material from formula',
                               exc_info=e)

        rs = self.materials.representative_structure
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
            atoms=nomad_atoms_from_ase_atoms(ase_atoms),
        )

        # --- register the node + derive formulas, elements, n_atoms,
        #     elemental_composition and the cell sub-section ---
        topology: dict[str, System] = {}
        add_system(conventional, topology)          # sets system_id, registers as root
        add_system_info(conventional, topology)     # fills formulas / elements / cell / composition

        # add_system_info does NOT set these, but the overview expects them:
        conventional.structural_type = 'bulk'
        conventional.dimensionality = '3D'
        if self.materials.material_key:
            conventional.material_id = self.materials.material_key

        # --- symmetry sub-section (SymmetryNew) ---
        try:
            symm = SymmetryAnalyzer(ase_atoms)   # optionally symmetry_tol=...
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
