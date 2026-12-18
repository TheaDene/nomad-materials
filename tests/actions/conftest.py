"""Shared fakes for the action tests: the environment of the activities
(options, directories, client, MBTR, uploads) without NOMAD's services."""

from pathlib import Path

import pytest

pytest.importorskip('temporalio')
pytest.importorskip('nomad')
pytest.importorskip('matid')
from nomad_fakes import FakeCalc, FakeClient  # noqa: E402

from nomad_materials.actions.materials import activities as A  # noqa: E402
from nomad_materials.actions.materials.uploads import UploadState  # noqa: E402
from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402


class FakeUploads:
    """Upload backend: an upload holds files (path -> bytes); processing
    finishes after ``polls`` status calls."""

    def __init__(self, polls=0, failing=()):
        self.uploads, self.created, self.processed, self.polls = {}, [], [], polls
        self.sent = []               # (upload_id, added paths, deleted paths)
        self.failing = set(failing)  # mainfiles NOMAD fails to process
        self.ends = 0                # NOMAD's end-of-processing clock

    def state(self, upload_id):
        u = self.uploads.get(upload_id)
        if u is None:
            return UploadState(exists=False)
        if u['processing'] and u['polls'] <= 0:
            self.ends += 1
            u.update(processing=False, status='SUCCESS', complete_epoch=self.ends)
        u['polls'] -= 1
        return UploadState(
            n_failed=0 if u['processing'] else len(self.failed_entries(upload_id)),
            exists=True,
            processing=u['processing'],
            status=u['status'],
            n_entries=len(u['files']),
            n_processed=0 if u['processing'] else len(u['files']),
            complete_epoch=u['complete_epoch'],
        )

    def failed_entries(self, upload_id):
        return [
            {
                'entry_id': f'E-{f}',
                'mainfile': f,
                'errors': ['MaterialsEntry.normalize: no formula'],
            }
            for f in sorted(self.uploads[upload_id]['files'])
            if f in self.failing
        ]

    def create(self, upload_id, user_id, name):
        self.created.append(upload_id)
        self.uploads[upload_id] = {
            'user': user_id,
            'name': name,
            'processing': False,
            'status': 'READY',
            'files': {},
            'polls': 0,
            'complete_epoch': 0.0,
        }

    def raw_file(self, upload_id, path):
        return self.uploads[upload_id]['files'].get(path)

    def update_and_process(self, upload_id, directory, delete):
        u = self.uploads[upload_id]
        for path in delete:
            for f in [f for f in u['files'] if f == path or f.startswith(path + '/')]:
                del u['files'][f]
        added = []
        if directory is not None:
            for p in sorted(Path(directory).glob('*/*.archive.json')):
                rel = p.relative_to(directory).as_posix()
                u['files'][rel] = p.read_bytes()
                added.append(rel)
        self.processed.append(upload_id)
        self.sent.append((upload_id, added, list(delete)))
        u.update(processing=True, status='PENDING', polls=self.polls)

    def all_files(self):
        """mainfile -> upload_id, over all uploads."""
        return {f: uid for uid, u in self.uploads.items() for f in u['files']}


@pytest.fixture
def env(tmp_path, monkeypatch):
    from nomad_materials.actions.materials import MaterialsActionEntryPoint

    def setup(root, polls=0, **options):
        options = {
            'k': 1,
            'chunk_size': 1,
            'upload_groups': 1,
            'cache_dir': str(root / 'stores'),
            'users': ['u1', 'u2'],  # who may run the action
            **options,
        }
        ep = MaterialsActionEntryPoint(name='MaterialsAction', **options)
        uploads = FakeUploads(polls)
        monkeypatch.setattr(A, 'load_options', lambda: ep)
        monkeypatch.setattr(A, 'materials_dir', lambda: root / 'materials')
        monkeypatch.setattr(A, 'make_client', lambda ro, cfg, ep: FakeClient())
        monkeypatch.setattr(A, 'MAKE_CALC', FakeCalc)
        monkeypatch.setattr(A, 'UPLOADS', uploads)
        return uploads

    monkeypatch.setattr(M, 'dscribe_version', lambda: 'test')
    return setup
