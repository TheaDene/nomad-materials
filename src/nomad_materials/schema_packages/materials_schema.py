from typing import (
    TYPE_CHECKING,
)
from datetime import datetime

if TYPE_CHECKING:
    from nomad.datamodel.datamodel import (
        EntryArchive,
    )
    from structlog.stdlib import (
        BoundLogger,
    )

from nomad.datamodel.data import Schema, EntryData
from nomad.metainfo import MEnum, MSection, Quantity, SchemaPackage, SubSection, JSON
# from .material_overview import MaterialPage

m_package = SchemaPackage(name='nomad_materials.schema_packages.materials_schema')

class Materials(Schema):
    material_key = Quantity(type=str)
    formula = Quantity(type=str)
    name = Quantity(type=str)

    elements = Quantity(type=str, shape=['*'])
    n_elements = Quantity(type=int)

    # unique_authors = Quantity(type=int)

    # --- Data coverage / provenance ---
    n_entries = Quantity(type=int, description='Number of source entries in this material bucket.')
    n_unique_authors = Quantity(type=int)
    n_unique_uploads = Quantity(type=int)
    n_unique_codes = Quantity(type=int)
    first_upload_time = Quantity(type=str, description='ISO8601 timestamp of earliest upload (string for simplicity).')
    last_upload_time = Quantity(type=str, description='ISO8601 timestamp of latest upload (string for simplicity).')


    source_entry_ids = Quantity(type=str, shape=['*'])
    representative_entry_id = Quantity(type=str)

    # band_gap_mean = Quantity(type=float)
    # space_group_most_common = Quantity(type=str)

    # --- Structure identity ---
    prototype_label = Quantity(type=str, description='Human-readable prototype label, e.g. diamond, rock salt.')
    pearson_symbol = Quantity(type=str, description='Pearson symbol, e.g. cF8, hP2.')
    crystal_system_most_common = Quantity(type=str)
    bravais_lattice_most_common = Quantity(type=str)
    space_group_most_common = Quantity(type=str)
    space_group_number_most_common = Quantity(type=int)

    # --- Consensus / ambiguity ---
    dominant_prototype_fraction = Quantity(type=float, description='Fraction of entries belonging to dominant prototype.')
    n_prototypes = Quantity(type=int, description='Number of prototype clusters observed for this material.')
    prototype_counts = Quantity(type=JSON, description='Optional JSON: list/dict of prototype->count or SG->count.')

    # --- Key properties (store distribution summaries, not only means) ---
    band_gap_mean = Quantity(type=float)
    band_gap_median = Quantity(type=float)
    band_gap_iqr = Quantity(type=float)
    band_gap_min = Quantity(type=float)
    band_gap_max = Quantity(type=float)
    metal_fraction = Quantity(type=float, description='Fraction of entries classified as metallic (gap ~ 0).')

    representative_structure = Quantity(
        type=JSON,
        description='Arbitrary JSON describing a representative structure'
    )

    nomad_gui_url = Quantity(type=str)


class MaterialsEntry(EntryData):
    """Top-level entry type that wraps the Materials."""
    materials = SubSection(sub_section=Materials, repeats=False)
    # page = SubSection(sub_section=MaterialPage, repeats=False)


m_package.__init_metainfo__()
