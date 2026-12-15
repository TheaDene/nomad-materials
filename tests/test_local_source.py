"""Local archive data (download.py -> data folder -> LocalArchiveSource) and
the parser running on it without any network access.

The fake API serves FULL archives (more runs, sections and quantities than
the pipeline reads) and applies ``required`` like the real API does, so the
tests check that the download keeps exactly what is read, under the full
archive paths, and that the local source answers every request like the API.
"""
import copy
import json
import socket

import pytest
import requests

pytest.importorskip("matid")
pytest.importorskip("nomad")
from ase.build import bulk  # noqa: E402
from nomad.datamodel import EntryArchive  # noqa: E402
from nomad_fakes import (  # noqa: E402
    MATERIALS,
    ORIGINAL_REF,
    FakeCalc,
    atoms_dict,
    material_of,
    no_cell_hit,
    nomad_cell_hit,
)

from nomad_materials.data_processing.materials_db import download as D  # noqa: E402
from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402
from nomad_materials.data_processing.materials_db.download import (  # noqa: E402
    DownloadError,
    download,
)
from nomad_materials.data_processing.materials_db.local_source import (  # noqa: E402
    DOWNLOAD_REQUIRED,
    LocalArchiveSource,
    LocalDataError,
    MaterialsDataSource,
    archive_store,
    prune,
)
from nomad_materials.data_processing.materials_db.nomad_api import (  # noqa: E402
    NomadClient,
)
from nomad_materials.data_processing.materials_db.nomad_data import (  # noqa: E402
    ARCHIVE_REQUIRED,
    ATOMS_REQUIRED,
)

TEMPLATES = {"fetch_archives": ARCHIVE_REQUIRED}
# the download template until 2026-12-07: ARCHIVE_REQUIRED plus all systems of
# all runs (for the former material-id recomputation)
OLD_DOWNLOAD_REQUIRED = {
    **{k: v for k, v in ARCHIVE_REQUIRED.items() if k != "run[0]"},
    "run": {"system": {"is_representative": "*", "atoms": ATOMS_REQUIRED}}}



def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and k in out else v
    return out


def full_archive(eid):
    """Everything the pipeline reads plus things it must not download."""
    mid = material_of(eid)
    a = (nomad_cell_hit if mid == "Q" else no_cell_hit)(eid, mid)["archive"]
    a["metadata"].update(upload_id=f"U-{mid}", authors=[{"name": "someone"}])
    a["results"]["material"].update(chemical_formula_hill="Si",
                                    symmetry={"space_group_number": 227},
                                    huge_quantity=[0.0] * 1000)
    a["results"]["material"]["topology"].insert(
        -1 if mid == "Q" else 1, {"label": "subsystem", "atoms_ref": ORIGINAL_REF})
    a["results"]["properties"] = {"electronic": {"dos": [0.0] * 1000}}
    run0 = a["run"][0]
    run0["system"][0]["atoms"]["velocities"] = [[0.0] * 3] * 2
    run0["calculation"] = [{"energy": {"total": {"value": -1.0}}}]
    a["run"].append({"system": [{"atoms": {"labels": ["X"]}}]})       # run[1]
    a["workflow2"] = {"name": "SinglePoint"}
    return a


class FakeAPI:
    """Applies ``required`` to full archives, like /entries/archive/query."""

    def __init__(self):
        self.archive_requests = []
        self.index_requests = []

    def iter_index(self, query, **_):
        ids = query["results.material.material_id"]["any"]
        self.index_requests.append(sorted(ids))
        for mid in ids:
            for eid in MATERIALS.get(mid, []):
                yield eid, mid

    def fetch_archives(self, ids, *, required=None, **_):
        self.archive_requests.append(list(ids))
        hits = [{"entry_id": e, "archive": prune(full_archive(e),
                                                 required or ARCHIVE_REQUIRED)}
                for e in ids if any(e in es for es in MATERIALS.values())]
        for h in hits:
            h["archive"]["m_ref_archives"] = {}           # as the API adds it
        return hits


def _download(tmp_path, mids=("Q", "R"), max_per_material=5, client=None, **kw):
    client = client or FakeAPI()
    manifest = download(client, tmp_path / "data", list(mids),
                        max_per_material=max_per_material, api="https://fake/api",
                        log=lambda m: None, **kw)
    return client, manifest


# --------------------------------------------------------------------------- #
def test_prune_keeps_the_archive_paths_and_only_what_is_asked():
    a = full_archive("q1")
    got = prune(a, ARCHIVE_REQUIRED)
    assert set(got) == {"metadata", "results", "run"}
    assert set(got["metadata"]) == {"entry_id", "upload_id"}         # no authors
    mat = got["results"]["material"]
    assert "huge_quantity" not in mat and "properties" not in got["results"]
    assert mat["symmetry"] == {"space_group_number": 227}            # *
    assert [t["label"] for t in mat["topology"]] == [
        "original", "subsystem", "conventional cell"]
    # atoms_ref is read as the reference string; run[0].system[-1] (one
    # system: flag and atoms) comes with the same request
    assert mat["topology"][0] == {"label": "original", "atoms_ref": ORIGINAL_REF}
    (run0,) = got["run"]
    assert run0 == {"system": [{"is_representative": True, "atoms": atoms_dict(
        bulk("Si", "diamond", a=5.47))}]}                  # no velocities


def test_resolved_reference_is_placed_like_the_api_does():
    """A reference to a later list item pads the list with None."""
    a = {"results": {"material": {"topology": [
        {"label": "original", "atoms_ref": "/run/0/system/2/atoms"}]}},
         "run": [{"system": [{"atoms": {"labels": ["A"]}}, {"atoms": {"labels": ["B"]}},
                             {"atoms": {"labels": ["C"], "velocities": [1]}}]}]}
    got = prune(a, {"results": {"material": {"topology": {
        "label": "*", "atoms_ref": {"labels": "*"}}}}})
    assert got["run"] == [{"system": [None, None, {"atoms": {"labels": ["C"]}}]}]


def test_download_writes_the_complete_index_and_a_sample(tmp_path):
    client, manifest = _download(tmp_path, max_per_material=1)
    data = tmp_path / "data"
    index = [json.loads(x) for x in (data / "index.jsonl").read_text().splitlines()]
    assert len(index) == 4                       # complete: every entry of Q and R
    archives = archive_store(data).latest()
    assert {e: h["material_id"] for e, h in archives.items()} == {
        "q1": "Q", "r1": "R"}                    # sample: the smallest entry id
    assert not list((data / "archives").glob("*.jsonl"))     # no file per material
    stored = archives["q1"]["archive"]
    assert stored == prune(full_archive("q1"), DOWNLOAD_REQUIRED)   # no m_ref_archives
    assert "workflow2" not in stored and "calculation" not in stored["run"][0]
    assert manifest["n_entries_in_index"] == 4 and manifest["n_archives"] == 2
    assert manifest["required"] == DOWNLOAD_REQUIRED
    assert manifest["max_per_material"] == 1 and manifest["material_ids"] == ["Q", "R"]


def test_download_resumes_and_refuses_a_different_sample(tmp_path, monkeypatch):
    client, _ = _download(tmp_path)
    assert sum(map(len, client.archive_requests)) == 4
    client, manifest = _download(tmp_path)               # again: nothing to fetch
    assert client.archive_requests == [] and client.index_requests == []
    client, _ = _download(tmp_path, refresh_index=True)
    assert client.index_requests == [["Q", "R"]] and client.archive_requests == []
    assert manifest["n_archives"] == 4 and manifest["format_version"] == 2
    with pytest.raises(DownloadError, match="max_per_material"):
        _download(tmp_path, max_per_material=10)
    with pytest.raises(DownloadError, match="query"):
        _download(tmp_path, query={"results.material.structural_type": "bulk"})


class Interrupted(Exception):
    pass


def test_an_interrupted_download_continues_where_it_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "ARCHIVES_PER_SHARD", 1)      # a shard per entry

    class Failing(FakeAPI):
        def fetch_archives(self, ids, **kw):
            if len(self.archive_requests) == 2:
                raise Interrupted
            return super().fetch_archives(ids, **kw)

    with pytest.raises(Interrupted):
        _download(tmp_path, client=Failing(), batch=1)
    assert archive_store(tmp_path / "data").stored_keys() == {"q1", "q2"}
    client, manifest = _download(tmp_path, batch=1)
    assert client.archive_requests == [["r1"], ["r2"]]
    assert manifest["n_archives"] == 4


def test_a_version_1_folder_is_converted_without_downloading(tmp_path):
    data = tmp_path / "data"
    (data / "archives").mkdir(parents=True)
    for mid, eids in MATERIALS.items():
        (data / "archives" / f"{mid}.jsonl").write_text("".join(
            json.dumps({"entry_id": e, "archive": prune(full_archive(e),
                                                        DOWNLOAD_REQUIRED)}) + "\n"
            for e in eids))
    (data / "index.jsonl").write_text("".join(
        json.dumps({"entry_id": e, "material_id": m}) + "\n"
        for m, es in MATERIALS.items() for e in es))
    (data / "manifest.json").write_text(json.dumps({
        "format_version": 1, "api": "https://fake/api", "nomad_version": "x",
        "query": {}, "max_per_material": 5, "required": DOWNLOAD_REQUIRED,
        "material_ids": ["Q", "R"]}))
    with pytest.raises(LocalDataError, match="old layout"):
        LocalArchiveSource(data)
    client, manifest = _download(tmp_path)
    assert client.archive_requests == [] and client.index_requests == []
    assert manifest["format_version"] == 2 and manifest["n_archives"] == 4
    assert not list((data / "archives").glob("*.jsonl"))
    local = LocalArchiveSource(data)
    (hit,) = local.fetch_archives(["q1"])
    assert hit["archive"] == prune(full_archive("q1"), ARCHIVE_REQUIRED)


def test_local_source_answers_like_the_api(tmp_path):
    api, _ = _download(tmp_path)
    local = LocalArchiveSource(tmp_path / "data")
    assert isinstance(local, MaterialsDataSource)
    assert isinstance(NomadClient(), MaterialsDataSource)
    query = {"results.material.material_id": {"any": ["Q", "R"]}}
    assert sorted(local.iter_index(query)) == sorted(api.iter_index(query))
    ids = ["q1", "q2", "r1", "r2"]
    for method in TEMPLATES:
        want = getattr(api, method)(ids)
        for h in want:
            h["archive"].pop("m_ref_archives")
        assert getattr(local, method)(ids) == want, method
    assert local.fetch_archives(["nope"]) == []


def test_folder_without_topology_is_refused(tmp_path):
    """Folders downloaded before the topology was read cannot give either
    structure: download again into a new folder."""
    _download(tmp_path, mids=["Q"])
    LocalArchiveSource(tmp_path / "data")                  # current download
    manifest = tmp_path / "data" / "manifest.json"
    old = json.loads(manifest.read_text())
    del old["required"]["results"]["material"]["topology"]
    manifest.write_text(json.dumps(old))
    with pytest.raises(LocalDataError, match="without results.material.topology"):
        LocalArchiveSource(tmp_path / "data")


def test_local_source_refuses_other_filters_and_lists_missing_materials(tmp_path):
    _download(tmp_path, mids=["Q"])
    local = LocalArchiveSource(tmp_path / "data")
    query = {"results.material.material_id": {"any": ["Q", "Z"]}}
    assert [m for _, m in local.iter_index(query)] == ["Q", "Q"]
    assert local.not_downloaded == ["Z"]
    with pytest.raises(LocalDataError, match="downloaded with"):
        list(local.iter_index({**query, "results.material.structural_type": "bulk"}))
    with pytest.raises(LocalDataError, match="manifest.json"):
        LocalArchiveSource(tmp_path / "nothing")


# --------------------------------------------------------------------------- #
# the parser on local data, without network
# --------------------------------------------------------------------------- #
class Logger:
    def __init__(self):
        self.events = []

    def __getattr__(self, level):
        return lambda event, **kw: self.events.append((level, event, kw))


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError("network access during local processing")
    monkeypatch.setattr(requests.Session, "request", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


def _parse(tmp_path, name, *, data_dir=None, client=None, config=None):
    from nomad_materials.parsers import MaterialsParserEntryPoint

    path = tmp_path / f"{name}.materials.json"
    path.write_text(json.dumps(config or {"material_ids": ["Q", "R"],
                                          "max_per_material": 5}))
    parser = MaterialsParserEntryPoint(
        name="MaterialsParser", k=1, data_dir=str(data_dir) if data_dir else None,
        cache_dir=str(tmp_path / f"cache-{name}")).load()
    if client is not None:
        parser.client = lambda cfg: client
    parser.make_calc = FakeCalc
    children = {m: EntryArchive() for m in ("Q", "R")}
    log = Logger()
    parser.parse(str(path), EntryArchive(), logger=log, child_archives=children)
    return children, log


def _comparable(child):
    d = child.data.m_to_dict()
    d.pop("figures", None)
    d.get("representative_selection", {}).pop("selected_at", None)
    for volatile in ("built", "config"):
        d.get("neighbourhood", {}).pop(volatile, None)
    return d


def test_parser_on_local_data_equals_the_api_run(tmp_path, monkeypatch, no_network):
    monkeypatch.setattr(M, "dscribe_version", lambda: "test")
    _download(tmp_path)
    via_api, _ = _parse(tmp_path, "api", client=FakeAPI())
    local, log = _parse(tmp_path, "local", data_dir=tmp_path / "data")
    assert not [e for level, e, _ in log.events if level in ("warning", "error")]
    for mid in ("Q", "R"):
        assert local[mid].data is not None
        assert _comparable(local[mid]) == _comparable(via_api[mid]), mid
    # R has no NOMAD cell: its cell came from MatID on the local run.system
    assert local["R"].data.coverage.representative_entry_id in MATERIALS["R"]
    assert local["Q"].data.coverage.n_entries == 2


def test_parser_warns_about_what_the_local_data_does_not_have(
        tmp_path, monkeypatch, no_network):
    monkeypatch.setattr(M, "dscribe_version", lambda: "test")
    _download(tmp_path, mids=["Q"], max_per_material=1)
    _, log = _parse(tmp_path, "local", data_dir=tmp_path / "data", config={
        "material_ids": ["Q", "R"], "max_per_material": 5,
        "api": "https://elsewhere/api"})
    warnings = " | ".join(e for level, e, _ in log.events if level == "warning")
    assert "'api' in the config file is ignored" in warnings
    assert "holds at most 1 entries per material" in warnings
    assert "1 material_ids are not in the local data folder" in warnings
    assert "R" in warnings


def test_an_interrupted_download_keeps_the_unfinished_shard(tmp_path):
    class Failing(FakeAPI):
        def fetch_archives(self, ids, **kw):
            if len(self.archive_requests) == 2:
                raise Interrupted
            return super().fetch_archives(ids, **kw)

    with pytest.raises(Interrupted):     # 2 archives, far below a full shard
        _download(tmp_path, client=Failing(), batch=1)
    assert archive_store(tmp_path / "data").stored_keys() == {"q1", "q2"}


def test_the_download_waits_out_rate_limits(tmp_path):
    from nomad_materials.data_processing.materials_db.nomad_api import (
        RateLimitAPIError,
    )

    class Limited(FakeAPI):
        n_limited = 0

        def fetch_archives(self, ids, **kw):
            if len(self.archive_requests) == 1 and self.n_limited < 2:
                self.n_limited += 1
                raise RateLimitAPIError("429")
            return super().fetch_archives(ids, **kw)

    waited = []
    client, manifest = _download(tmp_path, client=Limited(), batch=1,
                                 rate_limit_waits_s=(5, 7, 9), sleep=waited.append)
    assert waited == [5, 7]
    assert manifest["n_archives"] == 4

    waited.clear()
    with pytest.raises(RateLimitAPIError):               # limited for too long
        _download(tmp_path / "again", client=Limited(), batch=1,
                  rate_limit_waits_s=(5,), sleep=waited.append)
    assert waited == [5]
    assert archive_store(tmp_path / "again" / "data").stored_keys() == {"q1"}


def test_the_download_sorts_the_archives_by_material_and_readers_keep_few_shards(tmp_path,
                                                                      monkeypatch):
    monkeypatch.setattr(D, "ARCHIVES_PER_SHARD", 1)      # a shard per entry
    _download(tmp_path, mids=("Q",), batch=1)
    _download(tmp_path, mids=("Q", "R"), batch=1)          # a second run
    store = archive_store(tmp_path / "data")
    shards = list(store.shards())
    assert all("_compact-" in stem for stem, _ in shards)
    assert [m["min_key"] for _, m in shards] == ["q1", "q2", "r1", "r2"]

    src = LocalArchiveSource(tmp_path / "data")
    src.max_cached_shards = 2
    got = src.fetch_archives(["q1", "q2", "r1", "r2"])
    assert [h["entry_id"] for h in got] == ["q1", "q2", "r1", "r2"]
    assert len(src._shards) == 2 and src.n_shard_reads == 4


def test_download_stores_one_system_per_entry(tmp_path):
    """DOWNLOAD_REQUIRED = ARCHIVE_REQUIRED: only run[0].system[-1] is
    stored, not every system of every run."""
    from nomad_materials.data_processing.materials_db.local_source import (
        DOWNLOAD_REQUIRED,
    )

    assert DOWNLOAD_REQUIRED == ARCHIVE_REQUIRED
    _download(tmp_path, mids=["Q"])
    stored = archive_store(tmp_path / "data").latest()["q1"]["archive"]
    assert len(stored["run"]) == 1 and len(stored["run"][0]["system"]) == 1


def test_folder_downloaded_with_the_larger_template_is_read_the_same(tmp_path):
    """A folder written with the old, larger template (all systems of all
    runs) is a superset: it answers ARCHIVE_REQUIRED like the API."""
    api = FakeAPI()
    data = tmp_path / "old"
    store = archive_store(data)
    entries = [e for es in MATERIALS.values() for e in es]
    store.put_many(({"entry_id": e, "material_id": material_of(e),
                     "archive": prune(full_archive(e), OLD_DOWNLOAD_REQUIRED)}
                    for e in entries), generation=1, tag="old")
    (data / "index.jsonl").write_text("".join(
        json.dumps({"entry_id": e, "material_id": material_of(e)}) + "\n"
        for e in entries))
    (data / "manifest.json").write_text(json.dumps({
        "format_version": 2, "query": {}, "max_per_material": 5,
        "required": OLD_DOWNLOAD_REQUIRED, "material_ids": sorted(MATERIALS),
        "api": "https://fake/api"}))
    stored = store.latest()["q1"]["archive"]
    assert len(stored["run"]) == 2                     # every run was stored
    local = LocalArchiveSource(data)
    want = api.fetch_archives(entries)
    for h in want:
        h["archive"].pop("m_ref_archives")
    assert local.fetch_archives(entries) == want

