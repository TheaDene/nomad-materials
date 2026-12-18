"""NomadInternalSource with NOMAD's search, files and RequiredReader faked
(no Elasticsearch, MongoDB or uploads needed), and the choice of data
source from the entry point options."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from nomad_materials.data_processing.materials_db import oasis_source
from nomad_materials.data_processing.materials_db.local_source import (
    MaterialsDataSource,
    prune,
)
from nomad_materials.data_processing.materials_db.nomad_data import (
    ARCHIVE_REQUIRED,
)
from nomad_materials.data_processing.materials_db.oasis_source import (
    NomadInternalSource,
)

AIMS = "electronicparsers:fhiaims_parser_entry_point"
ARCHIVE_JSON = "parsers/archive"       # NOMAD's parser of the action's entries
OWN = next(iter(oasis_source.EXCLUDED_PARSERS))


def _archive(eid, uid, mid):
    return {"metadata": {"entry_id": eid, "upload_id": uid, "mainfile": "aims.out"},
            "results": {"material": {"material_id": mid, "elements": ["Si"],
                                     "chemical_formula_hill": "Si2",
                                     "symmetry": {"space_group_number": 227},
                                     "topology": [{
                                         "label": "original",
                                         "atoms_ref": "/run/0/system/0/atoms"}]}},
            "run": [{"system": [{"is_representative": True,
                                 "atoms": {"labels": ["Si", "Si"]}}],
                     "calculation": [{"energy": 1.0}]}]}


# entry_id -> (upload_id, material_id, parser_name); e9 is a MaterialsEntry
# of the former materials parser, e8 one of the action (archive.json, told
# apart by entry_type only; a material id here would be a bug elsewhere, it
# is still left out)
ENTRIES = {
    "e1": ("u1", "mA", AIMS), "e2": ("u1", "mA", AIMS), "e3": ("u2", "mB", AIMS),
    "e4": ("u2", "mB", AIMS), "e5": ("u3", "mA", AIMS), "e9": ("u9", "mA", OWN),
    "e8": ("u8", "mB", ARCHIVE_JSON),
    "e6": ("u6", "mA", AIMS), "e7": ("u7", "mC", AIMS),
}
# entries only their owners may see: in an unpublished upload, under embargo
PRIVATE = {"e6", "e7"}
ENTRY_TYPES = {"e8": "MaterialsEntry", "e9": "MaterialsEntry"}
NO_ARCHIVE = {"e4"}          # parse failed: in the index, no archive


@pytest.fixture
def nomad(monkeypatch, tmp_path):
    """Fake search (with page_after pagination), UploadFiles and
    RequiredReader; records the cwd at every archive read."""
    import nomad.archive
    import nomad.files
    import nomad.infrastructure
    import nomad.search
    from nomad.config import config

    monkeypatch.setattr(nomad.infrastructure, "elastic_client", object())
    monkeypatch.setattr(nomad.infrastructure, "mongo_client", object())
    monkeypatch.setattr(config.fs, "working_directory", str(tmp_path))
    calls = SimpleNamespace(searches=[], read=[], read_cwd=[], closed=[],
                            reader_users=[])

    def search(owner, query, pagination, required):
        q = query                           # the API query model: a dict
        calls.searches.append((owner, q, pagination.page_size))
        # as NOMAD: owner None (its own code only) sees everything
        ids = sorted(e for e in ENTRIES if owner is None or e not in PRIVATE)
        for key, value in q.items():
            want = set(value["any"] if isinstance(value, dict) else
                       getattr(value, "op", value))
            if key == "entry_id":
                ids = [e for e in ids if e in want]
            elif key == "results.material.material_id":
                ids = [e for e in ids if ENTRIES[e][1] in want]
        after = pagination.page_after_value
        ids = [e for e in ids if after is None or e > after]
        page = ids[:pagination.page_size]
        data = [{"entry_id": e, "upload_id": ENTRIES[e][0],
                 "parser_name": ENTRIES[e][2], "entry_type": ENTRY_TYPES.get(e),
                 "results": {"material": {"material_id": ENTRIES[e][1]}}}
                for e in page]
        more = len(ids) > len(page)
        return SimpleNamespace(data=data, pagination=SimpleNamespace(
            total=len(ids), next_page_after_value=page[-1] if more else None))

    class Files:
        """Upload files that can only be read: any other method fails."""

        def __init__(self, uid):
            self.uid = uid

        def __getattr__(self, name):
            raise AssertionError(f'upload files {self.uid}: {name} is not reading')

        def read_archive(self, eid):
            calls.read_cwd.append(os.getcwd())
            if eid in NO_ARCHIVE:
                raise KeyError(eid)
            calls.read.append(eid)
            uid, mid, _ = ENTRIES[eid]
            data = _archive(eid, uid, mid)

            class _Ctx:
                def __enter__(self_):
                    return data

                def __exit__(self_, *exc):
                    return False
            return _Ctx()

        def close(self):
            calls.closed.append(self.uid)

    class Reader:
        def __init__(self, required, user=None):
            self.required = required
            calls.reader_users.append(user)

        def read(self, archive, eid, uid):
            return prune(archive, self.required)

    monkeypatch.setattr(nomad.search, "search", search)
    monkeypatch.setattr(nomad.files.UploadFiles, "get",
                        staticmethod(lambda uid: None if uid == "gone" else Files(uid)))
    monkeypatch.setattr(nomad.archive, "RequiredReader", Reader)
    return calls


def test_it_is_a_materials_data_source(nomad):
    assert isinstance(NomadInternalSource(), MaterialsDataSource)


def test_the_index_pages_through_all_hits_and_skips_materials_entries(nomad):
    src = NomadInternalSource(page_size=2)
    got = list(src.iter_index({"results.material.material_id": {"any": ["mA", "mB"]}}))
    assert got == [("e1", "mA"), ("e2", "mA"), ("e3", "mB"), ("e4", "mB"),
                   ("e5", "mA")]           # e8, e9 (MaterialsEntry) left out
    assert src.n_requests == 4                        # 7 hits, pages of 2
    assert {owner for owner, _, _ in nomad.searches} == {"public"}


def test_archives_come_back_pruned_in_order_without_missing_ones(nomad, tmp_path):
    src = NomadInternalSource()
    cwd = os.getcwd()
    hits = src.fetch_archives(["e5", "e4", "e1", "nope"])
    assert [h["entry_id"] for h in hits] == ["e5", "e1"]      # e4 no archive
    archive = hits[0]["archive"]
    assert archive == prune(_archive("e5", "u3", "mA"), ARCHIVE_REQUIRED)
    assert "mainfile" not in archive["metadata"]
    # run[0].system[-1] only: its flag and atoms
    assert archive["run"] == [{"system": [{"is_representative": True,
                                           "atoms": {"labels": ["Si", "Si"]}}]}]
    # upload files are opened from NOMAD's working directory (relative
    # storage paths), and the caller's directory is restored afterwards
    assert set(nomad.read_cwd) == {str(tmp_path)}
    assert os.getcwd() == cwd
    assert sorted(nomad.closed) == ["u1", "u2", "u3"]


def test_only_public_entries_are_read(nomad):
    """Neither listed nor read, also when asked for by id: entries of
    unpublished uploads and entries under embargo. What is computed from an
    entry goes into uploads of other accounts."""
    src = NomadInternalSource()
    found = dict(src.iter_index(
        {"results.material.material_id": {"any": ["mA", "mB", "mC"]}}))
    assert found and not PRIVATE & set(found) and "mC" not in found.values()
    assert [h["entry_id"] for h in src.fetch_archives(["e6", "e1", "e7"])] == ["e1"]
    assert nomad.read == ["e1"] and nomad.closed == ["u1"]
    assert {owner for owner, _, _ in nomad.searches} == {"public"}
    assert nomad.reader_users == [None]          # no user: NOMAD's own check, too


@pytest.mark.parametrize("option", ["owner", "user_id"])
def test_no_option_shows_more_than_public_entries(nomad, option):
    from nomad_materials.actions.materials import MaterialsActionEntryPoint

    with pytest.raises(TypeError):
        NomadInternalSource(**{option: "u1"})
    assert not {"owner", "user_id", "oasis_owner"} & set(
        MaterialsActionEntryPoint.model_fields)


def test_one_archive_read_per_entry_includes_the_last_system(nomad):
    """No separate system request: the topology and run[0].system[-1] (the
    original when flagged is_representative) come with one archive read."""
    src = NomadInternalSource()
    assert not hasattr(src, "fetch_systems")
    (hit,) = src.fetch_archives(["e1"])
    (orig,) = hit["archive"]["results"]["material"]["topology"]
    assert orig == {"label": "original", "atoms_ref": "/run/0/system/0/atoms"}
    run = hit["archive"]["run"]
    assert len(run) == 1 and set(run[0]) == {"system"}       # no calculation
    assert set(run[0]["system"][0]) == {"is_representative", "atoms"}


def test_requests_are_reported_like_api_requests(nomad):
    src = NomadInternalSource()
    seen = []
    src.on_request = lambda **f: seen.append(f)
    list(src.iter_index({"results.material.material_id": {"any": ["mB"]}}))
    src.fetch_archives(["e3"])
    assert [f["endpoint"] for f in seen] == ["entries/query", "entries/archive/query"]
    assert [f["n_hits"] for f in seen] == [3, 1]     # search hits incl. e8
    assert seen[1]["required"] == "archive"


@pytest.mark.parametrize("options, expected", [
    ({}, "NomadClient"),
    ({"data_dir": "DATA"}, "LocalArchiveSource"),
    ({"source": "oasis", "data_dir": "DATA"}, "NomadInternalSource"),
    ({"source": "api", "data_dir": "DATA"}, "NomadClient"),
])
def test_the_options_pick_the_source(nomad, monkeypatch, tmp_path, options, expected):
    from nomad_materials.data_processing.materials_db import local_source
    from nomad_materials.data_processing.materials_db.runner import RunOptions

    monkeypatch.setattr(local_source.LocalArchiveSource, "__init__",
                        lambda self, root: None)
    client = RunOptions.from_mapping(options).make_client({})
    assert type(client).__name__ == expected


def test_an_unknown_source_is_refused(nomad):
    from nomad_materials.data_processing.materials_db.runner import RunOptions

    with pytest.raises(ValueError, match="unknown source"):
        RunOptions(source="ftp").make_client({})
    with pytest.raises(ValueError, match="needs data_dir"):
        RunOptions(source="local").make_client({})


def test_figure_links_follow_the_entry_url_template():
    from nomad_materials.data_processing.materials_db.runner import (
        DEFAULT_ENTRY_URL,
        entry_url_of,
    )

    assert entry_url_of(DEFAULT_ENTRY_URL)("E1") == "/apps/materials/E1"
    assert entry_url_of("https://x.org/gui/v2/apps/materials/{entry_id}")("E1") \
        == "https://x.org/gui/v2/apps/materials/E1"
    assert entry_url_of("") is None


def test_the_installation_is_only_read(nomad, tmp_path, monkeypatch):
    """The pipeline over NOMAD's own entries never writes to an upload, an
    entry or upload files: every write method fails, the fake upload files
    allow nothing but reading."""
    import nomad.files
    import nomad.processing

    from nomad_materials.data_processing.materials_db import mbtr as M
    from nomad_materials.data_processing.materials_db.layout import MaterialsRoot
    from nomad_materials.data_processing.materials_db.pipeline import process_materials

    writes = []

    def forbidden(name):
        def write(*a, **k):
            writes.append(name)
            raise AssertionError(f'write to the source: {name}')
        return write

    for cls, names in (
            (nomad.processing.Upload, ('save', 'delete', 'modify', 'update',
                                       'process_upload', 'delete_upload',
                                       'publish_upload', 'edit_upload_metadata')),
            (nomad.processing.Entry, ('save', 'delete', 'modify', 'update')),
            (nomad.files.StagingUploadFiles, ('add_rawfiles', 'delete_rawfiles',
                                              'write_archive', 'delete'))):
        for name in names:
            if hasattr(cls, name):
                monkeypatch.setattr(cls, name, forbidden(f'{cls.__name__}.{name}'))
    monkeypatch.setattr(M, 'dscribe_version', lambda: 'test')
    from nomad_fakes import FakeCalc

    report = process_materials(NomadInternalSource(), ['mA', 'mB'],
                               MaterialsRoot(tmp_path / 'stores'), work=tmp_path / 'w',
                               make_calc=FakeCalc, log=lambda m: None,
                               warn=lambda m: None)
    assert writes == []
    assert report['n_entries_fetched'] == 5      # asked for (e4 has no archive)
