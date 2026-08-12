# nomad-materials/src/nomad_materials/parsers/__init__.py
"""Parser entry point for the NOMAD Materials plugin.

Registers a ``MatchingParser`` that runs on a dropped ASE-SQLite ``.db`` file
and produces one ``MaterialsEntry`` archive **per ``material_id``** found in the
file. Every material is emitted as its own child entry; the mainfile/parent
entry is left empty (and is excluded from the Materials app by its
``filters_locked`` on the ``MaterialsEntry`` section definition). Matching is by
filename (``*.db``), the SQLite magic header, AND the presence of the ASE
schema tables (``systems``, ``text_key_values``) -- so SQLite files that are
not ASE databases are not claimed by this parser at all. ``read_structures``
additionally degrades gracefully (warning + empty result) should a matched
file turn out to be unreadable at parse time.
"""
from typing import Optional

from nomad.config.models.plugins import ParserEntryPoint
from pydantic import Field


class MaterialsParserEntryPoint(ParserEntryPoint):
    # --- parser-specific options ------------------- #
    material_id: Optional[str] = Field(
        None,
        description='If set, emit ONLY this material_id (one entry). If unset, '
                    'every material_id in the .db is emitted as its own entry.',
    )
    max_materials: int = Field(
        0,
        description='Cap on the number of materials (entries) emitted from a '
                    'single .db, keeping the largest by entry count. 0 = emit '
                    'all materials.',
    )
    representative_pick: str = Field(
        'auto',
        description="How to pick the representative structure within each "
                    "material: 'auto' (=struct-medoid), 'struct-medoid', "
                    "'median-volume' or 'first'.",
    )
    symmetry_engine: str = Field(
        'auto',
        description="Symmetry/topology backend: 'auto' (MatID then spglib), "
                    "'matid' or 'spglib'.",
    )
    # compute_consensus: bool = Field(
    #     True,
    #     description='Compute a per-member space-group histogram to fill the '
    #                 'consensus/ambiguity fields (dominant fraction, n prototypes).',
    # )
    # consensus_max_members: int = Field(
    #     300,
    #     description='Cap on the number of members analysed for the consensus '
    #                 'histogram (members are sub-sampled above this).',
    # )
    # max_listed_entries: int = Field(
    #     0,
    #     description='Cap on the number of source entries listed per material '
    #                 'archive (0 = list all). n_entries always reports the full '
    #                 'count.',
    # )

    def load(self):
        from nomad_materials.parsers.materials_parser import MaterialsParser

        return MaterialsParser(**self.dict())


materials_parser = MaterialsParserEntryPoint(
    name='MaterialsParser',
    description='Parses an ASE-SQLite (.db) of first-principles structures into '
                'one Materials archive per material_id, each emitted as a child '
                'entry (population-based representative).',
    # match *.db whose binary header is the SQLite magic string
    mainfile_name_re=r'.*\.db$',
    mainfile_binary_header_re=r'SQLite format 3',
    mainfile_mime_re=r'application/(x-sqlite3|vnd\.sqlite3|octet-stream)',
)
