from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from nomad.atomutils import Formula
from nomad.datamodel.data import Schema
from nomad.datamodel.results import Material
from nomad.metainfo import JSON, MSection, Quantity, SchemaPackage, SubSection

# from .material_overview import MaterialPage

m_package = SchemaPackage(name='nomad_materials.schema_packages.materials_schema')


class Materials(MSection):
    material_key = Quantity(type=str)
    formula = Quantity(type=str)
    name = Quantity(type=str)

    elements = Quantity(type=str, shape=['*'])
    n_elements = Quantity(type=int)

    # unique_authors = Quantity(type=int)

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

    # band_gap_mean = Quantity(type=float)
    # space_group_most_common = Quantity(type=str)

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
    band_gap_mean = Quantity(type=float)
    band_gap_median = Quantity(type=float)
    band_gap_iqr = Quantity(type=float)
    band_gap_min = Quantity(type=float)
    band_gap_max = Quantity(type=float)
    metal_fraction = Quantity(
        type=float, description='Fraction of entries classified as metallic (gap ~ 0).'
    )

    representative_structure = Quantity(
        type=JSON, description='Arbitrary JSON describing a representative structure'
    )

    nomad_gui_url = Quantity(type=str)
    description = Quantity(
        type=str, description='Human-readable description of the material.'
    )


class Entry(MSection):
    entry_id = Quantity(
        type=str, description='The unique identifier of the NOMAD entry.'
    )


class MaterialsEntry(Schema):
    """Top-level entry type that wraps the Materials."""

    materials = SubSection(sub_section=Materials, repeats=False)
    entries = SubSection(sub_section=Entry, repeats=True)
    # page = SubSection(sub_section=MaterialPage, repeats=False)

    def normalize(self, archive, logger):
        super().normalize()

        # Let's save the composition and structure into results.material
        if not archive.results.material:
            archive.results.material = Material()
            formula = Formula(self.data.materials.formula)
            formula.populate(archive.results.material)

        # Add the conventional system into results
        # topology: dict[str, System] = {}

        # ase_atoms = X

        # original = System(
        #     method='parser',
        #     label='original',
        #     description='A representative system chosen from the original simulation.',
        #     system_relation=Relation(type='root'),
        #     atoms_ref=atoms,
        # )

        # add_system(original, topology)
        # add_system_info(original, topology, masses=self.masses)

        # if topology:
        #     archive.results.topology.extend(list(topology.values))


m_package.__init_metainfo__()
