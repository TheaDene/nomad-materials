"""Activities of the materials action (ACTION_PLAN.md step 5), called as
plain functions: fake NOMAD client (nomad_fakes), fake MBTR, fake uploads.

  * a whole run gives one archive file per material, with the entry ids of
    the run's upload, and links across chunks;
  * every activity run twice gives the same files (idempotent);
  * an interrupted run, resumed, gives the same result as an uninterrupted
    one;
  * resume refuses another user or another configuration;
  * the upload is created once, also after a crash between choosing its id
    and creating it; processing is started once.
"""

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip('temporalio')
pytest.importorskip('nomad')
pytest.importorskip('matid')
from nomad_fakes import FakeCalc, FakeClient  # noqa: E402
from temporalio.exceptions import ApplicationError  # noqa: E402

from nomad_materials.actions.materials import activities as A  # noqa: E402
from nomad_materials.actions.materials.models import (  # noqa: E402
    BuildEntriesChunkInput,
    ComputeChunkInput,
    ComputeNeighborsInput,
    CreateUploadInput,
    FetchChunkInput,
    FinalizeRunInput,
    GetProcessingStatusInput,
    MaterialsWorkflowInput,
    PrepareRunInput,
    StartProcessingInput,
)
from nomad_materials.actions.materials.run_state import (  # noqa: E402
    RunDir,
    upload_id_of,
)
from nomad_materials.actions.materials.uploads import UploadState  # noqa: E402
from nomad_materials.data_processing.materials_db import mbtr as M  # noqa: E402

RUN = 'run-1'
IDS = ['Q', 'R']  # nomad_fakes: Q from the archive, R from MatID


class FakeUploads:
    """Upload backend: processing finishes after ``polls`` status calls."""

    def __init__(self, polls=0):
        self.uploads, self.created, self.processed, self.polls = {}, [], [], polls

    def state(self, upload_id):
        u = self.uploads.get(upload_id)
        if u is None:
            return UploadState(exists=False)
        if u['processing'] and u['polls'] <= 0:
            u.update(processing=False, status='SUCCESS')
        u['polls'] -= 1
        return UploadState(
            exists=True,
            processing=u['processing'],
            status=u['status'],
            n_entries=u['n'],
            n_processed=0 if u['processing'] else u['n'],
        )

    def create(self, upload_id, user_id, name):
        self.created.append(upload_id)
        self.uploads[upload_id] = {
            'user': user_id,
            'processing': False,
            'status': 'READY',
            'n': 0,
            'polls': 0,
        }

    def add_and_process(self, upload_id, directory):
        self.processed.append(upload_id)
        n = len(list(Path(directory).glob('*/*.archive.json')))
        self.uploads[upload_id].update(
            processing=True, status='PENDING', n=n, polls=self.polls
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    from nomad_materials.actions.materials import MaterialsActionEntryPoint

    def setup(root, polls=0, **options):
        ep = MaterialsActionEntryPoint(
            name='MaterialsAction',
            k=1,
            chunk_size=1,
            cache_dir=str(root / 'stores'),
            **options,
        )
        uploads = FakeUploads(polls)
        monkeypatch.setattr(A, 'load_options', lambda: ep)
        monkeypatch.setattr(A, 'materials_dir', lambda: root / 'materials')
        monkeypatch.setattr(A, 'make_client', lambda ro, cfg, ep: FakeClient())
        monkeypatch.setattr(A, 'MAKE_CALC', FakeCalc)
        monkeypatch.setattr(A, 'UPLOADS', uploads)
        return uploads

    monkeypatch.setattr(M, 'dscribe_version', lambda: 'test')
    return setup


def start(ids=IDS, user='u1', **kw):
    return A.prepare_run(
        PrepareRunInput(
            run_id=RUN,
            workflow_input=MaterialsWorkflowInput(
                user_id=user, material_ids=ids, max_per_material=5, **kw
            ),
        )
    )


def materials_phase(n_chunks, first=0):
    for i in range(first, n_chunks):
        A.fetch_chunk(FetchChunkInput(run_id=RUN, chunk_index=i))
        A.compute_chunk(ComputeChunkInput(run_id=RUN, chunk_index=i))


def rest(n_chunks):
    A.compute_neighbors(ComputeNeighborsInput(run_id=RUN))
    A.create_upload(CreateUploadInput(run_id=RUN))
    for i in range(n_chunks):
        A.build_entries_chunk(BuildEntriesChunkInput(run_id=RUN, chunk_index=i))
    status = A.start_processing(StartProcessingInput(run_id=RUN))
    while not status.done:
        status = A.get_processing_status(GetProcessingStatusInput(run_id=RUN))
    return A.finalize_run(FinalizeRunInput(run_id=RUN))


def run_all(root):
    out = start()
    materials_phase(out.n_chunks)
    return rest(out.n_chunks)


def run_dir(root):
    return RunDir(root / 'materials' / 'runs', RUN)


def archives(root):
    """{file in the upload: archive data} without the times of the run."""

    def strip(o):
        if isinstance(o, dict):
            return {
                k: strip(v)
                for k, v in o.items()
                if 'built' not in k and k != 'augmented_at'
            }
        return [strip(v) for v in o] if isinstance(o, list) else o

    d = run_dir(root).archives_dir
    return {
        str(p.relative_to(d)): strip(json.loads(p.read_text()))
        for p in sorted(d.glob('*/*.archive.json'))
    }


def diff_paths(a, b, path=''):
    """Paths where two JSON values differ (for assertion messages)."""
    if type(a) is not type(b):
        return [f'{path}: {a!r:.80} != {b!r:.80}']
    if isinstance(a, dict):
        return [
            p
            for k in sorted(set(a) | set(b))
            for p in (diff_paths(a.get(k), b.get(k), f'{path}/{k}'))
        ]
    if isinstance(a, list):
        if len(a) != len(b):
            return [f'{path}: {len(a)} != {len(b)} items']
        return [
            p
            for i, (x, y) in enumerate(zip(a, b))
            for p in diff_paths(x, y, f'{path}[{i}]')
        ]
    return [] if a == b else [f'{path}: {a!r:.80} != {b!r:.80}']


def tree(root):
    """Hash per file of the run directory and the stores (timing excluded)."""
    out = {}
    for base in (root / 'materials', root / 'stores'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and 'timing' not in p.parts:
                out[str(p.relative_to(root))] = hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
    return out


# --------------------------------------------------------------------------- #
def test_a_whole_run(env, tmp_path):
    from nomad import utils

    uploads = env(tmp_path, polls=2)
    out = run_all(tmp_path)
    upload_id = upload_id_of(RUN)
    assert out.upload_id == upload_id and out.n_materials == 2 and out.n_entries == 2
    assert uploads.created == [upload_id] and uploads.processed == [upload_id]
    files = archives(tmp_path)
    assert sorted(files) == ['chunk-00000/Q.archive.json', 'chunk-00001/R.archive.json']
    q, r = (files[f]['data'] for f in sorted(files))
    assert q['material_id'] == 'Q' and r['material_id'] == 'R'
    # Q (chunk 0) links to R (chunk 1): the entry id R has in this upload
    r_entry = utils.generate_entry_id(upload_id, 'chunk-00001/R.archive.json')
    assert q['knn_nearest_url'].endswith(r_entry)
    rd = run_dir(tmp_path)
    assert json.loads(rd.result_file.read_text())['output']['n_entries'] == 2
    assert rd.all_failures.exists()


def test_every_activity_twice_gives_the_same_files(env, tmp_path):
    env(tmp_path)
    out = start()
    snapshots = []
    for i in range(out.n_chunks):
        for act, inp in (
            (A.fetch_chunk, FetchChunkInput),
            (A.compute_chunk, ComputeChunkInput),
        ):
            first = act(inp(run_id=RUN, chunk_index=i))
            before = tree(tmp_path)
            again = act(inp(run_id=RUN, chunk_index=i))
            assert again.skipped and not first.skipped
            assert tree(tmp_path) == before
    for act, inp in (
        (A.compute_neighbors, ComputeNeighborsInput(run_id=RUN)),
        (A.create_upload, CreateUploadInput(run_id=RUN)),
    ):
        act(inp)
        before = tree(tmp_path)
        act(inp)
        assert tree(tmp_path) == before
    for i in range(out.n_chunks):
        inp = BuildEntriesChunkInput(run_id=RUN, chunk_index=i)
        A.build_entries_chunk(inp)
        before = tree(tmp_path)
        assert A.build_entries_chunk(inp).skipped
        assert tree(tmp_path) == before
        snapshots.append(before)
    first = rest(out.n_chunks)
    assert rest(out.n_chunks) == first  # everything again: no-op


@pytest.mark.parametrize(
    'stop_after',
    ['prepare', 'fetch 0', 'compute 0', 'fetch 1', 'neighbors', 'upload', 'entries 0'],
)
def test_interrupted_and_resumed_equals_uninterrupted(env, tmp_path, stop_after):
    env(tmp_path / 'a')
    whole = run_all(tmp_path / 'a')

    env(tmp_path / 'b')
    out = start()
    steps = [
        ('prepare', lambda: None),
        ('fetch 0', lambda: A.fetch_chunk(FetchChunkInput(run_id=RUN, chunk_index=0))),
        (
            'compute 0',
            lambda: A.compute_chunk(ComputeChunkInput(run_id=RUN, chunk_index=0)),
        ),
        ('fetch 1', lambda: A.fetch_chunk(FetchChunkInput(run_id=RUN, chunk_index=1))),
        (
            'compute 1',
            lambda: A.compute_chunk(ComputeChunkInput(run_id=RUN, chunk_index=1)),
        ),
        ('neighbors', lambda: A.compute_neighbors(ComputeNeighborsInput(run_id=RUN))),
        ('upload', lambda: A.create_upload(CreateUploadInput(run_id=RUN))),
        (
            'entries 0',
            lambda: A.build_entries_chunk(
                BuildEntriesChunkInput(run_id=RUN, chunk_index=0)
            ),
        ),
    ]
    for name, step in steps:
        step()
        if name == stop_after:
            break
    # a new action instance resumes: run id only, nothing else
    resumed = A.prepare_run(
        PrepareRunInput(
            run_id=RUN,
            workflow_input=MaterialsWorkflowInput(user_id='u1', resume_run_id=RUN),
        )
    )
    assert resumed.resumed and resumed.n_chunks == out.n_chunks
    if resumed.phase == 'materials':
        materials_phase(out.n_chunks, resumed.next_chunk)
    resumed_out = rest(out.n_chunks)
    assert resumed_out.model_dump(exclude={'failures_file'}) == whole.model_dump(
        exclude={'failures_file'}
    )
    got, want = archives(tmp_path / 'b'), archives(tmp_path / 'a')
    assert got == want, diff_paths(got, want)[:10]


def test_resume_position(env, tmp_path):
    env(tmp_path)
    start()
    rd = run_dir(tmp_path)
    assert rd.position() == ('materials', 0)
    materials_phase(1)
    assert rd.position() == ('materials', 1)
    materials_phase(2, 1)
    assert rd.position() == ('neighbors', 0)
    A.compute_neighbors(ComputeNeighborsInput(run_id=RUN))
    A.create_upload(CreateUploadInput(run_id=RUN))
    assert rd.position() == ('entries', 0)


def test_resume_refuses_another_user_or_configuration(env, tmp_path):
    env(tmp_path)
    start()
    with pytest.raises(ApplicationError, match='another user') as e:
        start(user='u2')
    assert e.value.non_retryable
    with pytest.raises(ApplicationError, match='another configuration') as e:
        start(ids=['Q'])
    assert e.value.non_retryable
    assert start().resumed  # the same input: fine
    with pytest.raises(ApplicationError, match='no run'):
        A.prepare_run(
            PrepareRunInput(
                run_id='other',
                workflow_input=MaterialsWorkflowInput(
                    user_id='u1', resume_run_id='other'
                ),
            )
        )


def test_resume_refuses_changed_deployment_options(env, tmp_path):
    env(tmp_path)
    start()
    env(tmp_path, symmetry_engine='spglib')
    with pytest.raises(ApplicationError, match='another configuration'):
        start()
    env(tmp_path, max_parallel=4, fetch_min_interval_s=1.0)  # not in the hash
    assert start().resumed


def test_upload_is_created_once_also_after_a_crash(env, tmp_path):
    uploads = env(tmp_path)
    out = start()
    materials_phase(out.n_chunks)
    rd = run_dir(tmp_path)
    # crash: the id was chosen and created, upload.json not updated yet
    uploads.create(upload_id_of(RUN), 'u1', 'x')
    rd.upload_file.parent.mkdir(parents=True, exist_ok=True)
    rd.upload_file.write_text(
        json.dumps({'upload_id': upload_id_of(RUN), 'created': False})
    )
    res = A.create_upload(CreateUploadInput(run_id=RUN))
    assert res.upload_id == upload_id_of(RUN) and not res.created
    assert uploads.created == [upload_id_of(RUN)]  # only the "crashed" one
    assert A.create_upload(CreateUploadInput(run_id=RUN)).created is False


def test_processing_is_started_once(env, tmp_path):
    uploads = env(tmp_path, polls=3)
    out = start()
    materials_phase(out.n_chunks)
    A.compute_neighbors(ComputeNeighborsInput(run_id=RUN))
    A.create_upload(CreateUploadInput(run_id=RUN))
    for i in range(out.n_chunks):
        A.build_entries_chunk(BuildEntriesChunkInput(run_id=RUN, chunk_index=i))
    first = A.start_processing(StartProcessingInput(run_id=RUN))
    assert not first.done
    A.start_processing(StartProcessingInput(run_id=RUN))
    assert uploads.processed == [upload_id_of(RUN)]
    # crash after processing started, before processing.json: not again
    run_dir(tmp_path).processing_file.unlink()
    A.start_processing(StartProcessingInput(run_id=RUN))
    assert uploads.processed == [upload_id_of(RUN)]


def test_failures_are_collected(env, tmp_path, monkeypatch):
    from nomad_fakes import FakeClient as Base

    class Missing(Base):
        def fetch_archives(self, ids):
            return [h for h in super().fetch_archives(ids) if h['entry_id'] != 'r2']

    env(tmp_path)
    monkeypatch.setattr(A, 'make_client', lambda ro, cfg, ep: Missing())
    out = run_all(tmp_path)
    failures = [
        json.loads(x) for x in run_dir(tmp_path).all_failures.read_text().splitlines()
    ]
    assert out.n_failures == len(failures) == 1
    assert failures[0] == {
        'material_id': 'R',
        'entry_id': 'r2',
        'stage': 'fetch',
        'reason': 'not returned by NOMAD',
    }
    assert out.n_entries == 2  # R still has r1


def test_activities_are_registered_with_their_input_models():
    import typing

    from temporalio import activity

    names = [activity._Definition.must_from_callable(f).name for f in A.ACTIVITIES]
    assert names == [
        A.NAME_PREFIX + n
        for n in (
            'prepare_run',
            'fetch_chunk',
            'compute_chunk',
            'compute_neighbors',
            'create_upload',
            'build_entries_chunk',
            'start_processing',
            'get_processing_status',
            'finalize_run',
        )
    ]
    for f in A.ACTIVITIES:
        hint = typing.get_type_hints(f)['data'].__name__
        camel = ''.join(p.capitalize() for p in f.__name__.split('_')) + 'Input'
        assert hint == camel


def test_timeouts_must_leave_room_for_the_rate_limit_waits():
    from pydantic import ValidationError

    from nomad_materials.actions.materials import MaterialsActionEntryPoint

    with pytest.raises(ValidationError, match='rate_limit_max_wait_s'):
        MaterialsActionEntryPoint(
            name='x', rate_limit_max_wait_s=3600, activity_timeout_s=3600
        )
    with pytest.raises(ValidationError, match='heartbeat'):
        MaterialsActionEntryPoint(name='x', heartbeat_timeout_s=60)
    MaterialsActionEntryPoint(name='x')  # the defaults fit


def test_activities_run_in_a_temporal_activity_context(env, tmp_path):
    """In Temporal's ActivityEnvironment (no server): the logger, the
    heartbeat thread and the non-retryable error work there."""
    from temporalio.testing import ActivityEnvironment

    env(tmp_path)
    act_env = ActivityEnvironment()
    heartbeats = []
    act_env.on_heartbeat = lambda *details: heartbeats.append(details)
    inp = PrepareRunInput(
        run_id=RUN,
        workflow_input=MaterialsWorkflowInput(
            user_id='u1', material_ids=IDS, max_per_material=5
        ),
    )
    out = act_env.run(A.prepare_run, inp)
    assert out.n_chunks == 2
    act_env.run(A.fetch_chunk, FetchChunkInput(run_id=RUN, chunk_index=0))
    with pytest.raises(ApplicationError) as e:
        act_env.run(
            A.prepare_run,
            PrepareRunInput(
                run_id=RUN,
                workflow_input=MaterialsWorkflowInput(
                    user_id='someone else', resume_run_id=RUN
                ),
            ),
        )
    assert e.value.non_retryable and e.value.type == 'RunConfigError'
