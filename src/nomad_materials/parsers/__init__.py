# nomad-materials/src/nomad_materials/parsers/__init__.py
"""Parser entry point for the NOMAD Materials plugin.

Registers ``MaterialsParser``: it runs on a ``*.materials.json`` file
(a list of material_ids plus options), runs the materials pipeline against
NOMAD and emits one ``MaterialsEntry`` child entry per material_id. The
mainfile/parent entry is left empty (it is excluded from the Materials app by
its ``filters_locked``).
"""
from typing import Optional

from nomad.config.models.plugins import ParserEntryPoint
from pydantic import Field


class MaterialsParserEntryPoint(ParserEntryPoint):
    # --- how the entries are filled ---------------------------------------- #
    symmetry_engine: str = Field(
        'auto',
        description="Symmetry/topology backend: 'auto' (MatID then spglib), "
                    "'matid' or 'spglib'.",
    )
    knn_descriptor: str = Field(
        'auto',
        description="Which descriptor the facetable kNN summary quantities "
                    "describe: 'auto' (prefers 'elem'), or an explicit "
                    "descriptor name such as 'elem', 'blind' or "
                    "'elem_samechem'. All descriptors are written to the "
                    "neighbour table regardless; this only selects which one "
                    "the scalars summarise.",
    )
    max_neighbors: int = Field(
        0,
        description='Cap on the number of neighbours listed per descriptor in '
                    'the nearest_neighbors table. 0 = list all of them.',
    )
    store_knn_config: bool = Field(
        True,
        description='Copy the descriptor configuration (MBTR settings and '
                    'species list) into knn_config on every entry. Keeps the '
                    'neighbour lists reproducible at the cost of duplicating a '
                    'few kB per entry.',
    )
    # --- where the pipeline reads from and caches -------------------------- #
    api: Optional[str] = Field(
        None,
        description='NOMAD API the material entries are read from when the '
                    'config file does not say (default: central NOMAD).',
    )
    cache_dir: Optional[str] = Field(
        None,
        description='Keep fetched archives and MBTRs here between reprocessings, '
                    'so an update only does the work for what changed. Unset = '
                    'everything is recomputed on every processing.',
    )
    species: str = Field(
        'observed',
        description="MBTR species list: 'observed', 'all' or a JSON file with a "
                    "'species' list.",
    )

    def load(self):
        from nomad_materials.parsers.materials_parser import (
            MaterialsParser,
        )

        return MaterialsParser(**self.dict())


materials_parser_entry_point = MaterialsParserEntryPoint(
    name='MaterialsParser',
    description='Reads a *.materials.json (material_ids and a cap per material), '
                'runs the materials pipeline against NOMAD and emits one Materials '
                'entry per material_id, with its nearest neighbours.',
    mainfile_name_re=r'.*\.materials\.json$',
    mainfile_mime_re=r'(application/json|text/.*)',
)
