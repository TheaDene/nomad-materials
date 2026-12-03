# nomad-materials/src/nomad_materials/parsers/__init__.py
"""Parser entry point for the NOMAD Materials plugin.

Registers ``MaterialsParser``: it runs on a ``*.materials.json`` file
(a list of material_ids plus options), runs the materials pipeline against
NOMAD and emits one ``MaterialsEntry`` child entry per material_id. The
mainfile/parent entry is left empty (it is excluded from the Materials app by
its ``filters_locked``).
"""
from nomad.config.models.plugins import ParserEntryPoint

from nomad_materials.pipeline_options import PipelineOptions


class MaterialsParserEntryPoint(PipelineOptions, ParserEntryPoint):
    # the pipeline options (symmetry_engine, ..., cache_dir, k, species) are
    # in pipeline_options.PipelineOptions, shared with the action entry point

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
