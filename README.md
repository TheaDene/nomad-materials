# nomad-materials

A NOMAD plugin with one entry per material: for every `material_id` of the
NOMAD encyclopedia it selects a representative structure among the material's
entries, describes it (symmetry, Wyckoff positions, conventional cell) and
finds the most similar materials (k nearest neighbours of MBTR descriptors).

## What the plugin provides

| Entry point | What it is |
|---|---|
| `materials_action` | NOMAD Action (Temporal, CPU worker) that runs the pipeline for a list of `material_id`s and writes one `MaterialsEntry` per material into a fixed set of uploads. Runs can be resumed. |
| `nomad_materials_schema` | `MaterialsEntry`: the data model of one material (coverage, symmetry, Wyckoff positions, resolved structure, neighbourhood, neighbour-graph statistics, figures). |
| `nomad_materials_app` | The **Materials** search app (`/apps/materials`). |
| `nomad_materials_parser` | The same pipeline run from a `*.materials.json` mainfile; for small test sets. |

The pipeline itself (`src/nomad_materials/data_processing/materials_db/`)
has three steps that only talk through files in a shared store directory:
records and descriptors per material, neighbour lists over all materials,
and the entries.

## Configuring the action

In `nomad.yaml`:

```yaml
plugins:
  entry_points:
    options:
      nomad_materials.actions.materials:materials_action:
        source: oasis            # this installation; or api (the NOMAD API in `api`),
                                 # local (files downloaded into `data_dir`)
        cache_dir: /shared/fs/materials-stores   # records, MBTRs, neighbours
        upload_groups: 400       # fixed uploads the entries are spread over
        upload_collection: materials
        compute_processes: 4
```

`cache_dir` must be reachable by every CPU worker. `upload_groups` and
`upload_collection` determine the upload ids: changing either moves every
material to new uploads. All options and their defaults are in
`src/nomad_materials/actions/materials/__init__.py` and
`src/nomad_materials/pipeline_options.py`.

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
