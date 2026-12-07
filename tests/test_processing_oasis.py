"""A *.materials.json processed by NOMAD's real processing (match, parse,
child entries, normalize, write archive, index), locally, against the running
mongo and elastic, but in a separate database, index and file directory
(never the Oasis' nomad_v1 / nomad_entries_v1 / .volumes). The NOMAD API is
faked (tests/nomad_fakes.py). Skipped when mongo or elastic is not reachable.
"""
import json
import socket
import uuid

import pytest

pytest.importorskip("nomad")
pytest.importorskip("matid")

from nomad_fakes import A_SI, CONFIG, MATERIALS, FakeClient  # noqa: E402

TEST_DB = "nomad_materials_test"
TEST_INDEX = "nomad_materials_test_entries"


def _reachable(host, port):
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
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

    from nomad import datamodel, infrastructure
    from nomad.archive import to_json
    from nomad.metainfo.elasticsearch_extension import entry_index

    from nomad_materials.parsers.materials_parser import MaterialsParser

    mp.setattr(MaterialsParser, "client", lambda self, cfg: FakeClient())
    infrastructure.setup_mongo()
    infrastructure.setup_elastic()

    from nomad.files import StagingUploadFiles, UploadFiles
    from nomad.processing import Entry, ProcessStatus, Upload

    mainfile = tmp / "si.materials.json"
    mainfile.write_text(CONFIG)
    user = datamodel.User(user_id=str(uuid.uuid4()), username="materials-test",
                          first_name="materials", last_name="test")
    # no keycloak: the upload's author is looked up for every log line
    mp.setattr(datamodel.User, "get", classmethod(lambda cls, *a, **kw: user))
    upload = Upload.create(main_author=user, upload_name="materials test")
    StagingUploadFiles(upload.upload_id, create=True)
    try:
        main = upload.put_file_and_process_local(str(mainfile), "")
        entries = list(Entry.objects(upload_id=upload.upload_id))
        uf = UploadFiles.get(upload.upload_id)
        archives = {}
        for e in entries:
            with uf.read_archive(e.entry_id) as r:
                a = r[e.entry_id]
                archives[e.mainfile_key] = a if isinstance(a, dict) else to_json(a)
        # the action's route: the built data sections as <mid>.archive.json
        # in an upload of their own, parsed by NOMAD's archive.json parser
        action_dir = tmp / "action_upload"
        action_dir.mkdir()
        for mid in MATERIALS:
            (action_dir / f"{mid}.archive.json").write_text(
                json.dumps({"data": archives[mid]["data"]}))
        action_upload = Upload.create(main_author=user, upload_name="action test")
        StagingUploadFiles(action_upload.upload_id, create=True)
        for path in sorted(action_dir.iterdir()):
            action_upload.put_file_and_process_local(str(path), "")
        action_entries = list(Entry.objects(upload_id=action_upload.upload_id))
        action_files = UploadFiles.get(action_upload.upload_id)
        action_archives = {}
        for e in action_entries:
            with action_files.read_archive(e.entry_id) as r:
                action_archives[e.entry_id] = to_json(r[e.entry_id])
        yield dict(main=main, entries=entries, archives=archives,
                   status=ProcessStatus, action_entries=action_entries,
                   action_archives=action_archives)
    finally:
        try:
            infrastructure.mongo_client.drop_database(TEST_DB)
            if entry_index.elastic_client.indices.exists(index=TEST_INDEX):
                entry_index.elastic_client.indices.delete(index=TEST_INDEX)
        finally:
            mp.undo()


def test_child_entries_processed(processed):
    assert processed["main"] is not None
    keys = sorted(str(e.mainfile_key) for e in processed["entries"])
    assert keys == sorted(["None", *MATERIALS])
    for e in processed["entries"]:
        assert e.process_status == processed["status"].SUCCESS, e.errors


@pytest.mark.parametrize("mid", sorted(MATERIALS))
def test_saved_archive_has_the_figure(processed, mid):
    data = processed["archives"][mid]["data"]
    figs = data.get("figures") or []
    assert [f["label"] for f in figs] == ["Graph", "Position in the Database"]
    assert figs[0]["figure"]["data"]


@pytest.mark.parametrize("mid", sorted(MATERIALS))
def test_saved_archive_keeps_the_structure_in_the_data_section(processed, mid):
    """After NOMAD's full processing the resolved cell is in the data section
    (SI, metres) and results.material holds exactly the elements
    (ACTION_PLAN.md, Invariants): NOMAD's results normalizer adds nothing."""
    archive = processed["archives"][mid]
    rs = archive["data"]["resolved_structure"]
    assert len(rs["labels"]) == 8
    assert rs["lattice_vectors"][0][0] == pytest.approx(A_SI * 1e-10)
    assert "check_problems" not in rs
    assert archive["results"]["material"] == {"elements": ["Si"]}


def test_timing_summary_on_the_mainfile_entry(processed):
    logs = processed["archives"][None].get("processing_logs") or []
    events = {lg.get("event"): lg for lg in logs}
    assert "nearest-neighbour figures attached" in events
    assert "pipeline timing summary" in events


def test_an_app_search_with_an_element_filter_finds_the_materials_entries(processed):
    """Entries as the action writes them (archive.json, NOMAD's own parser),
    found with the Materials app's locked filter plus the periodic table's
    filter on results.material.elements."""
    from nomad.app.v1.models import MetadataPagination
    from nomad.metainfo.elasticsearch_extension import entry_index
    from nomad.search import search

    from nomad_materials.apps import MATERIALS as APP

    action_entries = processed["action_entries"]
    assert len(action_entries) == len(MATERIALS)
    for e in action_entries:
        assert e.process_status == processed["status"].SUCCESS, e.errors
    entry_index.elastic_client.indices.refresh(index=TEST_INDEX)
    locked = {f"{k}:all": v for k, v in APP.app.filters_locked.items()}
    upload_id = action_entries[0].upload_id

    def found(elements):
        page = search(owner=None, query={
            **locked, "upload_id": upload_id,
            "results.material.elements:any": elements},
            pagination=MetadataPagination(page_size=10))
        for h in page.data:
            # the index derives these from the Material section definition
            # (n_elements, elements_exclusive from elements; structural_type's
            # default); the entry itself writes only the elements
            assert h["results"]["material"] == {
                "elements": ["Si"], "n_elements": 1, "elements_exclusive": "Si",
                "structural_type": "not processed"}
        return sorted(h["data"]["material_id"] for h in page.data)

    assert found(["Si"]) == sorted(MATERIALS)
    assert found(["O"]) == []
    for archive in processed["action_archives"].values():   # stored: only elements
        assert archive["results"]["material"] == {"elements": ["Si"]}
