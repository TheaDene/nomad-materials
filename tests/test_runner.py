"""materials_db/runner.py: the deployment options, the run config, and
run_materials, the whole pipeline in one process (the other tests' driver)."""
import json

import pytest

pytest.importorskip("matid")
pytest.importorskip("nomad")
from nomad.datamodel import EntryArchive, EntryMetadata  # noqa: E402
from nomad_fakes import CONFIG, FakeCalc, FakeClient  # noqa: E402

from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402
from nomad_materials.data_processing.materials_db import runner  # noqa: E402
from nomad_materials.data_processing.materials_db.layout import KNN_K  # noqa: E402


@pytest.fixture(autouse=True)
def _no_dscribe(monkeypatch):
    monkeypatch.setattr(M, "dscribe_version", lambda: "test")


def test_options_from_entry_point_dict():
    opts = runner.RunOptions.from_mapping({
        "k": None, "source": "", "api": "", "max_neighbors": "3",
        "store_knn_config": 0, "name": "MaterialsAction",
        "task_queue": "cpu-task"})
    assert opts.k == KNN_K and opts.source == "auto" and opts.api is None
    assert opts.max_neighbors == 3 and opts.store_knn_config is False
    assert opts.default_api == runner.CENTRAL_API


def test_settings_only_take_config_settings():
    opts = runner.RunOptions(k=4, species="all")
    s = opts.settings({"k": 9, "species": "observed", "max_per_material": 7})
    assert (s.k, s.species, s.max_per_material) == (4, "all", 7)


@pytest.mark.parametrize("cfg, ok", [
    ({"material_ids": ["a"]}, True),
    ({"material_ids": []}, False),
    ({"material_ids": ["a", ""]}, False),
    ({"material_ids": "a"}, False),
    (["a"], False),
])
def test_check_config(cfg, ok):
    assert (runner.check_config(cfg) is not None) == ok


def _entries(tmp_path):
    return {m: EntryArchive(metadata=EntryMetadata(entry_id=f"ME-{m}"))
            for m in json.loads(CONFIG)["material_ids"]}


def test_run_materials_fills_the_archives(tmp_path):
    opts = runner.RunOptions(k=1, cache_dir=str(tmp_path / "c2"))
    direct = _entries(tmp_path)
    report = runner.run_materials(
        opts, json.loads(CONFIG), key="run", make_client=lambda cfg: FakeClient(),
        archives=direct, entry_ids={m: f"ME-{m}" for m in direct},
        make_calc=FakeCalc)

    assert report["n_materials"] == 2
    assert (tmp_path / "c2" / "run").is_dir()          # work dir under key
    assert all(len(a.data.neighbourhood.nearest_neighbors.rank) == 1
               for a in direct.values())
    # the two materials are each other's only neighbour
    assert [r["material_id"] for r in
            direct["Q"].data.neighbourhood.nearest_neighbors.rows()] == ["R"]
    assert [r["material_id"] for r in
            direct["R"].data.neighbourhood.nearest_neighbors.rows()] == ["Q"]
