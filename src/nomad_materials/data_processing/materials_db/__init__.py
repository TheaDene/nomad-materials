"""The materials pipeline the materials action (actions/materials) runs:
material_ids -> NOMAD entries -> representative per material, MBTR, k nearest
neighbours. Three steps, see layout.py: pipeline.process_materials,
neighbours.compute_neighbours, entries.build_entries."""
