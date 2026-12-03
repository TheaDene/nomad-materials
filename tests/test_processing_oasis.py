"""A *.materials.json processed by NOMAD's real processing (match, parse,
child entries, normalize, write archive, index), locally, against the running
mongo and elastic, but in a separate database, index and file directory
(never the Oasis' nomad_v1 / nomad_entries_v1 / .volumes). The NOMAD API is
faked (tests/nomad_fakes.py). Skipped when mongo or elastic is not reachable.
"""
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
        yield dict(main=main, entries=entries, archives=archives,
                   status=ProcessStatus)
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
def test_saved_archive_has_topology_atoms(processed, mid):
    from nomad.datamodel.results import System

    if "atoms" not in System.m_def.all_properties:
        pytest.skip("nomad-schema-plugin-run / -simulation-workflow not installed")
    top = processed["archives"][mid]["results"]["material"]["topology"][0]
    assert len(top["atoms"]["labels"]) == 8
    assert top["atoms"]["lattice_vectors"][0][0] == pytest.approx(A_SI * 1e-10)
    assert top["cell"]["a"] == pytest.approx(A_SI * 1e-10)


def test_timing_summary_on_the_mainfile_entry(processed):
    logs = processed["archives"][None].get("processing_logs") or []
    events = {lg.get("event"): lg for lg in logs}
    assert "nearest-neighbour figures attached" in events
    assert "pipeline timing summary" in events
