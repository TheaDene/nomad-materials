#nomad-materials/src/nomad_materials/schema_package/__init__.py
from pydantic import Field
from nomad.config.models.plugins import SchemaPackageEntryPoint


class MaterialsSchemaPackageEntryPoint(SchemaPackageEntryPoint):
    # parameter: int = Field(0, description='Custom configuration parameter')

    def load(self):
        from nomad_materials.schema_packages.materials_schema import m_package
        return m_package


materials_schema_entry_point = MaterialsSchemaPackageEntryPoint(
    name='MaterialsSchema',
    description='Schema for the NOMAD Materials plugin.',
)
