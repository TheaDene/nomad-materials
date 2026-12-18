"""The action's entries processed by NOMAD's real processing (match,
NOMAD's archive.json parser, normalize, write archive, index), locally,
against the running mongo and elastic, but in a separate database, index and
file directory (never the Oasis' nomad_v1 / nomad_entries_v1 / .volumes).
The entries are built as the action builds them (runner.run_materials,
entries.write_archives into one folder per material) from a faked NOMAD API
(tests/nomad_fakes.py). Skipped when mongo or elastic is not reachable.
"""
import json
import socket
import uuid
from pathlib import Path

import pytest

pytest.importorskip("nomad")
pytest.importorskip("matid")
pytest.importorskip("temporalio")

from nomad_fakes import A_SI, CONFIG, MATERIALS, FakeClient, run_pipeline  # noqa: E402

TEST_DB = "nomad_materials_test"
TEST_INDEX = "nomad_materials_test_entries"


def _reachable(host, port):
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def processed(tmp_path_factory):  # noqa: PLR0915 - one step-by-step procedure
    from nomad.config import config

    if not (_reachable(config.mongo.host, config.mongo.port)
            and _reachable(config.elastic.host, config.elastic.port)):
        pytest.skip("mongo or elastic not reachable")

    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("nomad_fs")
    mp.setattr(config.mongo, "db_name", TEST_DB)
    mp.setattr(config.elastic, "entries_index", TEST_INDEX)
    for d in ("staging", "public", "tmp"):
        (tmp / d).mkdir()
        mp.setattr(config.fs, d, str(tmp / d))

    from nomad import datamodel, infrastructure, utils
    from nomad.archive import to_json
    from nomad.metainfo.elasticsearch_extension import entry_index

    from nomad_materials.actions.materials.run_state import mainfile
    from nomad_materials.data_processing.materials_db.entries import write_archives

    infrastructure.setup_mongo()
    infrastructure.setup_elastic()

    from nomad.files import StagingUploadFiles, UploadFiles
    from nomad.processing import Entry, ProcessStatus, Upload

    user = datamodel.User(user_id=str(uuid.uuid4()), username="materials-test",
                          first_name="materials", last_name="test")
    # no keycloak: the upload's author is looked up for every log line
    mp.setattr(datamodel.User, "get", classmethod(lambda cls, *a, **kw: user))
    upload = Upload.create(main_author=user, upload_name="materials test")
    StagingUploadFiles(upload.upload_id, create=True)
    try:
        # the action's entries step: data sections with the entry ids they
        # get in this upload (the figures link to them), one folder each
        entry_ids = {m: utils.generate_entry_id(upload.upload_id, mainfile(m))
                     for m in MATERIALS}
        built = {m: datamodel.EntryArchive(metadata=datamodel.EntryMetadata(
            entry_id=entry_ids[m], upload_id=upload.upload_id,
            mainfile=mainfile(m))) for m in MATERIALS}
        run_pipeline(json.loads(CONFIG), built, client=FakeClient())
        for path in write_archives(built, tmp / "action_upload", own_folder=True):
            upload.put_file_and_process_local(str(path), path.parent.name)
        entries = list(Entry.objects(upload_id=upload.upload_id))
        files = UploadFiles.get(upload.upload_id)
        archives = {}
        for e in entries:
            with files.read_archive(e.entry_id) as r:
                a = r[e.entry_id]
                archives[Path(e.mainfile).parent.name] = (
                    a if isinstance(a, dict) else to_json(a))
        yield dict(entries=entries, archives=archives, entry_ids=entry_ids,
                   status=ProcessStatus)
    finally:
        try:
            infrastructure.mongo_client.drop_database(TEST_DB)
            if entry_index.elastic_client.indices.exists(index=TEST_INDEX):
                entry_index.elastic_client.indices.delete(index=TEST_INDEX)
        finally:
            mp.undo()


def test_every_entry_processed_with_the_id_the_action_gave_it(processed):
    entries = processed["entries"]
    assert sorted(e.mainfile for e in entries) == sorted(
        f"{m}/{m}.archive.json" for m in MATERIALS)
    for e in entries:
        assert e.process_status == processed["status"].SUCCESS, e.errors
        assert e.entry_id == processed["entry_ids"][e.mainfile.split("/")[0]]


def test_maintenance_asks_nomads_database_which_entries_exist(processed):
    from nomad_materials.data_processing.materials_db.maintenance import (
        _entries_in_nomad,
    )

    there = set(processed["entry_ids"].values())
    assert _entries_in_nomad([*there, "gone"]) == there
    assert _entries_in_nomad([]) == set()


@pytest.mark.parametrize("mid", sorted(MATERIALS))
def test_saved_archive_has_the_figure(processed, mid):
    data = processed["archives"][mid]["data"]
    figs = data.get("figures") or []
    assert [f["label"] for f in figs] == ["Graph", "Position in the Database"]
    assert figs[0]["figure"]["data"]


@pytest.mark.parametrize("mid", sorted(MATERIALS))
def test_saved_archive_keeps_the_structure_in_the_data_section(processed, mid):
    """After NOMAD's full processing the resolved cell is in the data section
    (SI, metres) and results.material holds exactly the elements and one
    topology node (invariants: materials_schema.py): NOMAD adds nothing."""
    archive = processed["archives"][mid]
    rs = archive["data"]["resolved_structure"]
    assert len(rs["labels"]) == 8
    assert rs["lattice_vectors"][0][0] == pytest.approx(A_SI * 1e-10)
    assert "check_problems" not in rs
    material = archive["results"]["material"]
    assert set(material) == {"elements", "topology"}
    assert material["elements"] == ["Si"] and len(material["topology"]) == 1
    node = material["topology"][0]
    assert node["atoms"]["lattice_vectors"][0][0] == pytest.approx(A_SI * 1e-10)
    assert node["cell"]["a"] == pytest.approx(A_SI * 1e-10)
    assert "method" not in archive["results"]


def test_an_app_search_with_an_element_filter_finds_the_materials_entries(processed):
    """The action's entries found with the Materials app's locked filter plus
    the periodic table's filter on results.material.elements."""
    from nomad.app.v1.models import MetadataPagination
    from nomad.metainfo.elasticsearch_extension import entry_index
    from nomad.search import search

    from nomad_materials.apps import MATERIALS as APP

    entries = processed["entries"]
    assert len(entries) == len(MATERIALS)
    entry_index.elastic_client.indices.refresh(index=TEST_INDEX)
    locked = {f"{k}:all": v for k, v in APP.app.filters_locked.items()}
    upload_id = entries[0].upload_id

    def found(elements):
        page = search(owner=None, query={
            **locked, "upload_id": upload_id,
            "results.material.elements:any": elements},
            pagination=MetadataPagination(page_size=10))
        for h in page.data:
            # the index derives these from the Material section definition
            # (n_elements, elements_exclusive from elements; structural_type's
            # default); the entry itself writes only the elements
            material = h["results"]["material"]
            assert "material_id" not in material and "symmetry" not in material
            assert "method" not in h["results"]
            assert {k: material[k] for k in INDEX_MATERIAL_SCALARS} == {
                "elements": ["Si"], "n_elements": 1, "elements_exclusive": "Si",
                "structural_type": "not processed"}
            assert not [k for k in material if k.startswith("chemical_formula")]
        return sorted(h["data"]["material_id"] for h in page.data)

    assert found(["Si"]) == sorted(MATERIALS)
    assert found(["O"]) == []
    for archive in processed["archives"].values():
        assert set(archive["results"]["material"]) == {"elements", "topology"}
        assert "method" not in archive["results"]


INDEX_MATERIAL_SCALARS = ("elements", "n_elements", "elements_exclusive",
                          "structural_type")


def test_the_calculations_app_does_not_list_the_materials_entries(processed):
    """NOMAD's Calculations app (locked filter: results.method.simulation.
    program_name present) finds none of the MaterialsEntries; the Materials
    app's locked filter finds all of them."""
    from nomad.app.v1.models import MetadataPagination
    from nomad.config import config
    from nomad.metainfo.elasticsearch_extension import entry_index
    from nomad.search import search

    from nomad_materials.apps import MATERIALS as APP

    entry_index.elastic_client.indices.refresh(index=TEST_INDEX)
    apps = {ep.app.path: ep.app
            for ep in config.plugins.entry_points.filtered_values()
            if getattr(ep, "app", None) is not None}
    calculations = apps["calculations"].filters_locked
    assert calculations == {"quantities": "results.method.simulation.program_name"}
    upload_id = processed["entries"][0].upload_id

    def total(locked):
        query = {"upload_id": upload_id}
        for key, value in locked.items():
            query[f"{key}:all"] = value if isinstance(value, list) else [value]
        page = search(owner=None, query=query,
                      pagination=MetadataPagination(page_size=0))
        return page.pagination.total

    assert total(calculations) == 0
    assert total(APP.app.filters_locked) == len(MATERIALS)
