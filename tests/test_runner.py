"""materials_db/runner.py: the pipeline driver without the parser (the code
the Action uses). The parser is a thin wrapper around it, so both must give
the same entries."""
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
        "store_knn_config": 0, "name": "MaterialsParser",
        "mainfile_name_re": r".*\.materials\.json$"})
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


def _data(archives):
    return {m: a.data.m_to_dict() for m, a in archives.items()}


def test_run_materials_equals_parser(tmp_path):
    from nomad_materials.parsers import MaterialsParserEntryPoint

    # the parser
    path = tmp_path / "x.materials.json"
    path.write_text(CONFIG)
    parser = MaterialsParserEntryPoint(
        name="MaterialsParser", k=1, cache_dir=str(tmp_path / "c1")).load()
    parser.client = lambda cfg: FakeClient()
    parser.make_calc = FakeCalc
    by_parser = _entries(tmp_path)
    parser.parse(str(path), EntryArchive(), child_archives=by_parser)

    # the driver alone, as the Action calls it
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

    def strip(d):        # build times differ between the two runs
        return json.loads(json.dumps(d, default=str),
                          object_hook=lambda o: {k: v for k, v in o.items()
                                                 if "built" not in k
                                                 and k != "selected_at"})
    assert strip(_data(direct)) == strip(_data(by_parser))
