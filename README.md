# nomad-materials

A NOMAD plugin with one entry per material: for every `material_id` of the
NOMAD encyclopedia it selects a representative structure among the material's
entries, describes it (symmetry, Wyckoff positions, conventional cell) and
finds the most similar materials (k nearest neighbours of MBTR descriptors).

## How it works

A NOMAD Action (Temporal, CPU worker) builds one `MaterialsEntry` per
`material_id` in three steps:

1. **Records.** It reads the material's calculation entries, picks a
   representative structure, and resolves its conventional cell, symmetry
   and Wyckoff positions (from NOMAD's topology, or MatID if the topology
   doesn't have them).
2. **Neighbours.** It computes an MBTR descriptor per material and the k
   nearest neighbours among *all* materials processed so far (cosine
   similarity, k = 10 by default), plus neighbour-graph statistics.
3. **Entries.** It writes one `<material_id>/<material_id>.archive.json` per
   material into a fixed set of uploads, and NOMAD processes them with its
   own archive.json parser.

The calculation entries come from the installation itself (`oasis`), the
NOMAD API (`api`), or a local folder (`local`, written by
`materials_db/download.py`).

The steps only communicate through shared stores in `cache_dir`: records,
MBTRs and neighbour lists. These are reused across runs, so a new run
recomputes only what changed, and NOMAD is sent only the entries that
changed. Every run keeps its state in a run folder: a failed run is resumed
by its `run_id`, and a resume is refused if the user, the configuration or
the deployment options changed.

## What the plugin provides

| Entry point | What it is |
|---|---|
| `materials_action` | NOMAD Action (Temporal, CPU worker) that runs the pipeline for a list of `material_id`s and writes one `MaterialsEntry` per material into a fixed set of uploads. Runs can be resumed. |
| `nomad_materials_schema` | `MaterialsEntry`: the data model of one material (coverage, symmetry, Wyckoff positions, resolved structure, neighbourhood, neighbour-graph statistics, figures). |
| `nomad_materials_app` | The **Materials** search app (`/apps/materials`). |

`normalize` of `MaterialsEntry` computes nothing: it checks the resolved
structure and copies exactly `results.material.elements` and one topology
node into `results`, so NOMAD's search and the Materials app can use them.

## Configuring the action

In `nomad.yaml`:

```yaml
plugins:
  entry_points:
    options:
      nomad_materials.actions.materials:materials_action:
        users: [<user id>]       # who may run the action (NOMAD user ids)
        source: oasis            # this installation; or api (the NOMAD API in `api`),
                                 # local (files downloaded into `data_dir`)
        cache_dir: /shared/fs/materials-stores   # records, MBTRs, neighbours
        upload_groups: 400       # fixed uploads the entries are spread over
        upload_collection: materials
        compute_processes: 4
```

**Nobody can run the action until its users are selected**, with `users` (NOMAD
user ids) and/or `groups` (ids of NOMAD user groups). Anybody else is refused
when they start or resume a run. `groups: [all]` opens it to every logged-in
user: a run takes a lot of computing time, so only do this on an installation
where you trust all users.

`cache_dir` must be reachable by every CPU worker. `upload_groups` and
`upload_collection` determine the upload ids: changing either moves every
material to new uploads. All options and their defaults are in
`src/nomad_materials/actions/materials/__init__.py` and
`src/nomad_materials/pipeline_options.py`.

## Code overview

1. `src/nomad_materials/actions/materials/workflows.py`: how a run proceeds.
2. `src/nomad_materials/actions/materials/activities.py`: the steps, resume
   and the upload groups.
3. `src/nomad_materials/data_processing/materials_db/layout.py`: the three
   pipeline steps and the stores.
4. `src/nomad_materials/schema_packages/materials_schema.py`: the data model
   and what `normalize` does.

The standalone pipeline in `dev/` is the earlier prototype; it is not part
of the plugin and is excluded from linting.

## Tests and validation

The tests (`tests/`) run without network or a running NOMAD: the NOMAD API,
NOMAD's uploads and the MBTR calculation are faked, and the workflow runs on
Temporal's time-skipping test server. The tests in
`tests/test_processing_oasis.py` run NOMAD's real processing and search
against a local MongoDB/Elasticsearch, in a separate database and index;
they are skipped when neither is reachable.

Crash and resume are tested:
- a run interrupted after any step and resumed gives exactly the same
  entries as an uninterrupted run;
- crashes in the middle of a chunk, around creating an upload and around
  starting NOMAD's processing are tested separately;
- a material whose computation hangs is stopped after a timeout, and the
  rest of its chunk carries on.

Measured on a local Oasis (NOMAD 2.0.1, December 2026), 1000 Si materials
from local files:

| | First run | Rerun, nothing changed |
|---|---|---|
| Fetch | 66 s | 1.6 s |
| Compute (records, MBTRs) | 212 s | 1.8 s (all reused) |
| Build entries | 16 s | 14 s |
| NOMAD processing | ~4.7 min | none (0 entries sent) |

## Known limitations

- **The real NOMAD upload calls** (`actions/materials/uploads.py`) are faked
  in the tests; they were checked by hand on a local Oasis.
- **Two runs writing to the same stores at once:** the stores are built for
  it (append-only, newest row wins), but no test covers it.
- **Uploads are processed one at a time:** on a default NOMAD installation,
  the internal worker processes one upload at a time. NOMAD's processing
  then dominates large runs (about 0.1–0.3 s per entry locally), so a large
  deployment may need more processing workers.
- **`pipeline.compute_materials`** is long and could be split up.

## Changes in 0.5.0

Breaking changes compared with 0.3.0:
- **The action's users must be selected** in `nomad.yaml`
  ([Configuring the action](#configuring-the-action)).
- **The `.db` parser is removed.** Entries are created only by the action.
  Its structure code moved to `materials_db/structure_builder.py`.
- **The schema is regrouped** into subsections (`coverage`,
  `parent_symmetry`, `representative_selection`, `neighbourhood`,
  `neighbourhood_graph`, `wyckoff_positions`, `resolved_structure`), and
  `normalize` no longer runs MatID. Entries made by the old parser would
  need to be rebuilt with the action.
- **`nomad-lab>=2.0.1`** is required (Actions/Temporal).
- **The `dev` extra** pulls in `nomad-lab[infrastructure]` (Temporal,
  MongoDB client), so the action's tests can run.

This plugin was generated with `Cookiecutter` along with `@nomad`'s [`cookiecutter-nomad-plugin`](https://github.com/FAIRmat-NFDI/cookiecutter-nomad-plugin) template.

## Development

If you want to develop locally this plugin, clone the project and in the plugin folder, create a virtual environment (you can use Python 3.10, 3.11 or 3.12):
```sh
git clone https://github.com/TheaDene/nomad-materials.git
cd nomad-materials
python3.11 -m venv .pyenv
. .pyenv/bin/activate
```

Make sure to have `pip` upgraded:
```sh
pip install --upgrade pip
```

We recommend installing `uv` for fast pip installation of the packages:
```sh
pip install uv
```

Install the plugin with its development and pipeline dependencies (NOMAD,
Temporal, MatID, dscribe, spglib):
```sh
uv pip install -e '.[dev,cpu-action]'
```

### Run the tests

You can run locally the tests:
```sh
python -m pytest -sv tests
```

where the `-s` and `-v` options toggle the output verbosity.

Our CI/CD pipeline produces a more comprehensive test report using the `pytest-cov` package. You can generate a local coverage report:
```sh
uv pip install pytest-cov
python -m pytest --cov=src tests
```

### Run linting and auto-formatting

We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting the code. Ruff auto-formatting is also a part of the GitHub workflow actions. You can run locally:
```sh
ruff check .
ruff format . --check
```

### Debugging

For interactive debugging of the tests, use `pytest` with the `--pdb` flag. We recommend using an IDE for debugging, e.g., _VSCode_. If that is the case, add the following snippet to your `.vscode/launch.json`:
```json
{
  "configurations": [
      {
        "name": "<descriptive tag>",
        "type": "debugpy",
        "request": "launch",
        "cwd": "${workspaceFolder}",
        "program": "${workspaceFolder}/.pyenv/bin/pytest",
        "justMyCode": true,
        "env": {
            "_PYTEST_RAISE": "1"
        },
        "args": [
            "-sv",
            "--pdb",
            "<path-to-plugin-tests>",
        ]
    }
  ]
}
```

where `<path-to-plugin-tests>` must be changed to the local path to the test module to be debugged.

The settings configuration file `.vscode/settings.json` automatically applies the linting and formatting upon saving the modified file.

### Documentation on Github pages

To view the documentation locally, install the related packages using:
```sh
uv pip install -r requirements_docs.txt
```

Run the documentation server:
```sh
mkdocs serve
```

## Adding this plugin to NOMAD

Currently, NOMAD has two distinct flavors that are relevant depending on your role as an user:
1. [A NOMAD Oasis](#adding-this-plugin-in-your-nomad-oasis): any user with a NOMAD Oasis instance.
2. [Local NOMAD installation and the source code of NOMAD](#adding-this-plugin-in-your-local-nomad-installation-and-the-source-code-of-nomad): internal developers.

### Adding this plugin in your NOMAD Oasis

Read the [NOMAD plugin documentation](https://nomad-lab.eu/prod/v1/staging/docs/howto/oasis/plugins_install.html) for all details on how to deploy the plugin on your NOMAD instance.

### Adding this plugin in your local NOMAD installation and the source code of NOMAD

We now recommend using the dedicated [`nomad-distro-dev`](https://github.com/FAIRmat-NFDI/nomad-distro-dev) repository to simplify the process. Please refer to that repository for detailed instructions.

### Template update

We use [`cruft`](https://github.com/cruft/cruft) to update the project based on template changes. To run the check for updates locally, run `cruft update` in the root of the project. More details see the instructions on [`cruft` website](https://cruft.github.io/cruft/#updating-a-project).

## Main contributors
| Name | E-mail     |
|------|------------|
| Thea Denell | [thea.denell@physik.hu-berlin.de](mailto:thea.denell@physik.hu-berlin.de)
