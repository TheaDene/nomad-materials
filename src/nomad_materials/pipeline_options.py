"""Deployment options of the materials pipeline, shared by the parser entry
point (parsers/) and the action entry point (actions/). Mirrors
materials_db.runner.RunOptions, which the pipeline itself uses
(``RunOptions.from_mapping(entry_point.model_dump())``)."""

from pydantic import BaseModel, Field

from nomad_materials.data_processing.materials_db.layout import KNN_K


class PipelineOptions(BaseModel):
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
                    "neighbor table regardless; this only selects which one "
                    "the scalars summarise.",
    )
    max_neighbors: int = Field(
        0,
        description='Cap on the number of neighbors listed per descriptor in '
                    'the nearest_neighbors table. 0 = list all of them.',
    )
    store_knn_config: bool = Field(
        True,
        description='Copy the descriptor configuration (MBTR settings and '
                    'species list) into knn_config on every entry. Keeps the '
                    'neighbor lists reproducible at the cost of duplicating a '
                    'few kB per entry.',
    )
    entry_url: str | None = Field(
        '/apps/materials/{entry_id}',
        description="Link target of the formulas in the nearest-neighbor "
                    "figure, with {entry_id} for the neighbor's materials entry. "
                    "The default is a path on the GUI's own host (NOMAD GUI v2: "
                    "/apps/<app path>/<entry_id>); give a full URL if the GUI "
                    "lives under another base path, e.g. "
                    "'https://example.org/nomad-oasis/gui/v2/apps/materials/"
                    "{entry_id}'. Empty: no links.",
    )
    # --- where the pipeline reads from and caches -------------------------- #
    source: str = Field(
        'auto',
        description="Where the material entries are read from: 'oasis' (this "
                    "NOMAD installation's own entries, read internally: no HTTP, "
                    "unpublished entries included), 'api' (the NOMAD API in "
                    "'api'), 'local' (the folder in 'data_dir'), or 'auto' "
                    "('local' if data_dir is set, else 'api').",
    )
    api: str | None = Field(
        None,
        description='NOMAD API the material entries are read from when the '
                    'config file does not say (default: central NOMAD).',
    )
    data_dir: str | None = Field(
        None,
        description='Read the material entries from this local folder instead '
                    'of the NOMAD API (no network). Written by '
                    'nomad_materials.data_processing.materials_db.download. When '
                    'set, "api" (here and in config files) is not used.',
    )
    cache_dir: str | None = Field(
        None,
        description='Shared directory for the MBTR feature store and the '
                    'materials registry of ALL *.materials.json files, plus the '
                    'fetched archives per file. Needed for nearest neighbors '
                    'across files: must be one directory every processing worker '
                    'can reach. Unset = neighbors only within the same file, and '
                    'everything is recomputed on every processing.',
    )
    k: int = Field(
        KNN_K,
        description='k of the nearest-neighbor lists, one value for every '
                    'kNN-derived quantity (mean similarity, in-degree, mutual '
                    'neighbors, figures). A "k" in a *.materials.json is '
                    'ignored.',
    )
    species: str = Field(
        'all',
        description="MBTR species list: 'all' (the 118 elements), or a JSON file "
                    "with a 'species' list. Must stay fixed for a cache_dir: MBTRs "
                    "are only comparable (and only share a feature store) with the "
                    "same list. 'observed' (the elements of each file) is for "
                    "tests only: every file then gets its own feature store.",
    )
