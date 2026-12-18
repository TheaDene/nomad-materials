"""Activities of the materials action, called as
plain functions: fake NOMAD client (nomad_fakes), fake MBTR, fake uploads.

  * a whole run gives one archive file per material, with the entry ids of
    the run's upload, and links across chunks;
  * every activity run twice gives the same files (idempotent);
  * an interrupted run, resumed, gives the same result as an uninterrupted
    one, also after a crash in the middle of a chunk (the MBTRs saved before
    it are reused);
  * resume refuses another user or another configuration;
  * the upload is created once, also after a crash between choosing its id
    and creating it; processing is started once, and a group is sent to
    NOMAD once, also after a crash around the request.
"""

import hashlib
import json

import pytest

pytest.importorskip('temporalio')
pytest.importorskip('nomad')
pytest.importorskip('matid')
from temporalio.exceptions import ApplicationError  # noqa: E402

from nomad_materials.actions.materials import activities as A  # noqa: E402
from nomad_materials.actions.materials.models import (  # noqa: E402
    BuildEntriesChunkInput,
    ComputeChunkInput,
    ComputeGraphStatsInput,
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
    group_upload_id,
)

pytestmark = pytest.mark.slow  # worker processes / Temporal test server

RUN = 'run-1'
IDS = ['Q', 'R']  # nomad_fakes: Q from the archive, R from MatID
# the tests' only upload group (env: upload_groups=1)
GROUP = group_upload_id('materials', 1, 0)


def start(ids=IDS, user='u1', run=RUN, **kw):
    return A.prepare_run(
        PrepareRunInput(
            run_id=run,
            workflow_input=MaterialsWorkflowInput(
                user_id=user, material_ids=ids, max_per_material=5, **kw
            ),
        )
    )


def materials_phase(n_chunks, first=0, run=RUN):
    for i in range(first, n_chunks):
        A.fetch_chunk(FetchChunkInput(run_id=run, chunk_index=i))
        A.compute_chunk(ComputeChunkInput(run_id=run, chunk_index=i))


def rest(n_chunks, run=RUN):
    A.compute_neighbors(ComputeNeighborsInput(run_id=run))
    A.compute_graph_stats(ComputeGraphStatsInput(run_id=run))
    A.create_upload(CreateUploadInput(run_id=run))
    for i in range(n_chunks):
        A.build_entries_chunk(BuildEntriesChunkInput(run_id=run, chunk_index=i))
    status = A.start_processing(StartProcessingInput(run_id=run))
    while not status.done:
        status = A.get_processing_status(GetProcessingStatusInput(run_id=run))
    return A.finalize_run(FinalizeRunInput(run_id=run))


def run_all(root, ids=IDS, run=RUN):
    out = start(ids, run=run)
    materials_phase(out.n_chunks, run=run)
    return rest(out.n_chunks, run=run)


def run_dir(root, run=RUN):
    return RunDir(root / 'materials' / 'runs', run)


def archives(root):
    """{file in the upload: archive data} without the times of the run."""

    def strip(o):
        if isinstance(o, dict):
            return {
                k: strip(v)
                for k, v in o.items()
                if 'built' not in k and k != 'selected_at'
            }
        return [strip(v) for v in o] if isinstance(o, list) else o

    d = run_dir(root).archives_dir
    return {
        str(p.relative_to(d)): strip(json.loads(p.read_text()))
        for p in sorted(d.glob('*/*/*.archive.json'))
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
    assert out.upload_ids == [GROUP] and out.n_materials == 2 and out.n_entries == 2
    assert out.n_sent == 2 and out.n_deleted == 0
    assert uploads.created == [GROUP] and uploads.processed == [GROUP]
    # each material alone in its folder, in the upload and in the run
    assert sorted(uploads.uploads[GROUP]['files']) == ['Q/Q.archive.json',
                                                      'R/R.archive.json']
    files = archives(tmp_path)
    assert sorted(files) == ['group-00000/Q/Q.archive.json',
                             'group-00000/R/R.archive.json']
    q, r = (files[f]['data'] for f in sorted(files))
    assert q['material_id'] == 'Q' and r['material_id'] == 'R'
    # Q (chunk 0) links to R (chunk 1): the entry id R has in its upload
    r_entry = utils.generate_entry_id(GROUP, 'R/R.archive.json')
    assert q['neighbourhood']['nearest_url'].endswith(r_entry)
    rd = run_dir(tmp_path)
    assert json.loads(rd.result_file.read_text())['output']['n_entries'] == 2
    assert rd.all_failures.exists()


def test_entries_carry_current_graph_stats(env, tmp_path):
    """With the option graph_stats (default): every list is rebuilt, the
    statistics come from that build, and the entries' figure is current."""
    from types import SimpleNamespace

    from nomad_materials.data_processing.materials_db.position_figure import (
        is_current,
    )

    env(tmp_path)
    run_all(tmp_path)
    rd = run_dir(tmp_path)
    assert json.loads(rd.neighbors_done.read_text())['full']
    stats = json.loads(rd.graph_stats_done.read_text())
    assert stats['n_materials'] == len(IDS) and stats['built']
    for f in sorted(rd.archives_dir.glob('*/*/*.archive.json')):
        data = json.loads(f.read_text())['data']
        graph, hood = data['neighbourhood_graph'], data['neighbourhood']
        assert graph['list_built'] == hood['built'] == stats['built']
        assert graph['in_degree'] == 1  # two materials: each lists the other
        assert graph['uniqueness'] and graph['has_mutual']
        assert is_current(SimpleNamespace(neighbourhood=SimpleNamespace(**hood),
                                          neighbourhood_graph=SimpleNamespace(**graph)))


def test_without_graph_stats_only_the_runs_lists_are_computed(env, tmp_path):
    env(tmp_path, graph_stats=False)
    run_all(tmp_path)
    rd = run_dir(tmp_path)
    assert not json.loads(rd.neighbors_done.read_text())['full']
    assert json.loads(rd.graph_stats_done.read_text())['skipped']
    for f in sorted(rd.archives_dir.glob('*/*/*.archive.json')):
        data = json.loads(f.read_text())['data']
        assert data['neighbourhood']['built'] and 'neighbourhood_graph' not in data


def test_timing_files_keep_the_per_material_times(env, tmp_path):
    env(tmp_path)
    run_all(tmp_path)
    timing = run_dir(tmp_path).path / 'timing'

    def items(name):
        return json.loads((timing / f'{name}.json').read_text())['items']

    def ids(recs):
        return [r['material_id'] for r in recs]

    q, r = items('compute_chunk-0'), items('compute_chunk-1')
    for stage in ('query', 'structures', 'representative', 'symmetry', 'mbtr'):
        assert ids(q[stage]) == ['Q'] and ids(r[stage]) == ['R'], stage
        assert all(x['duration_s'] >= 0 for x in q[stage] + r[stage])
    # Q has NOMAD's conventional cell, R needs MatID: timed per entry
    assert 'matid' not in q
    (m,) = r['matid']
    assert m['n_matid'] >= 1 and len(m['entry_s']) == m['n_matid']
    assert m['duration_s'] == pytest.approx(sum(m['entry_s']), abs=1e-5)
    assert r['structures'][0]['n_matid'] == m['n_matid']
    assert r['structures'][0]['n_entries_fetched'] >= 1
    assert ids(items('build_entries_chunk-0')['write_entries']) == ['Q']
    assert ids(items('build_entries_chunk-1')['write_entries']) == ['R']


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
        (A.compute_graph_stats, ComputeGraphStatsInput(run_id=RUN)),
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
    [
        'prepare', 'fetch 0', 'compute 0', 'fetch 1', 'neighbors', 'graph stats',
        'upload', 'entries 0',
    ],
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
        (
            'graph stats',
            lambda: A.compute_graph_stats(ComputeGraphStatsInput(run_id=RUN)),
        ),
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


@pytest.mark.parametrize('relative', [False, True])
def test_a_stored_id_that_is_a_path_deletes_nothing(env, tmp_path, relative):
    """build_entries_chunk deletes the folder of every material of its chunk
    before writing it. The ids come from the run directory, which may have
    been prepared before the input was checked: one that leaves the run's
    archives is refused, and nothing is deleted."""
    env(tmp_path)
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'keep.txt').write_text('keep')
    out = start()
    materials_phase(out.n_chunks)
    A.compute_neighbors(ComputeNeighborsInput(run_id=RUN))
    A.compute_graph_stats(ComputeGraphStatsInput(run_id=RUN))
    A.create_upload(CreateUploadInput(run_id=RUN))
    run = run_dir(tmp_path)
    group = run.archives_group(0)
    group.mkdir(parents=True)                   # so that '..' can be resolved
    up = len(group.relative_to(tmp_path).parts)
    bad = '../' * up + 'outside' if relative else str(outside)
    assert (group / bad).resolve() == outside
    run.chunk_file(0).write_text(json.dumps([bad]))
    with pytest.raises(ApplicationError, match='not a material id') as err:
        A.build_entries_chunk(BuildEntriesChunkInput(run_id=RUN, chunk_index=0))
    assert err.value.non_retryable
    assert (outside / 'keep.txt').read_text() == 'keep'


def test_a_crash_mid_chunk_keeps_the_mbtrs_saved_so_far(env, tmp_path, monkeypatch):
    """The worker dies while computing a chunk (Q and R): after Q's MBTR was
    saved (MBTR_FLUSH_EVERY materials at a time; 1 here), before R's. The
    retried chunk reuses Q's MBTR, computes only R's, and the run ends with
    the same entries as an uninterrupted one."""
    from nomad_materials.data_processing.materials_db import pipeline
    from nomad_materials.data_processing.materials_db.store import ShardWriter

    env(tmp_path / 'a', chunk_size=2)
    whole = run_all(tmp_path / 'a')

    env(tmp_path / 'b', chunk_size=2)
    monkeypatch.setattr(pipeline, 'MBTR_FLUSH_EVERY', 1)
    real = ShardWriter.add_row

    def killed_at_r(self, material_id, *args, **kw):
        if material_id == 'R':
            raise RuntimeError('worker killed')
        return real(self, material_id, *args, **kw)

    monkeypatch.setattr(ShardWriter, 'add_row', killed_at_r)
    out = start()
    assert out.n_chunks == 1
    A.fetch_chunk(FetchChunkInput(run_id=RUN, chunk_index=0))
    with pytest.raises(RuntimeError, match='worker killed'):
        A.compute_chunk(ComputeChunkInput(run_id=RUN, chunk_index=0))
    run = run_dir(tmp_path / 'b')
    assert not run.compute_done(0).exists()

    monkeypatch.setattr(ShardWriter, 'add_row', real)     # Temporal's retry
    A.compute_chunk(ComputeChunkInput(run_id=RUN, chunk_index=0))
    timing = json.loads((run.path / 'timing' / 'compute_chunk-0.json').read_text())
    assert [x['material_id'] for x in timing['items']['mbtr']] == ['R']

    result = rest(1)
    assert result.model_dump(exclude={'failures_file'}) == whole.model_dump(
        exclude={'failures_file'})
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
    assert rd.position() == ('graph_stats', 0)
    A.compute_graph_stats(ComputeGraphStatsInput(run_id=RUN))
    A.create_upload(CreateUploadInput(run_id=RUN))
    assert rd.position() == ('entries', 0)


@pytest.fixture
def members(monkeypatch):
    """NOMAD's user groups, faked: group id -> members. As in NOMAD, everybody
    is in the group 'all'."""
    from nomad.mongo.groups import MongoUserGroup

    groups = {'team': ['u1']}
    monkeypatch.setattr(
        MongoUserGroup, 'get_ids_by_user_id',
        lambda user_id: ['all'] + [g for g, m in groups.items() if user_id in m])
    return groups


@pytest.mark.parametrize('options', [
    {'users': None}, {'users': []}, {'users': [], 'groups': []}])
def test_nobody_may_run_the_action_until_users_are_selected(env, tmp_path, options):
    """NOMAD's API lets every logged-in user start an action without users
    and groups."""
    env(tmp_path, **options)
    with pytest.raises(ApplicationError, match='nomad.yaml') as e:
        start()
    assert e.value.type == 'RunConfigError' and e.value.non_retryable
    assert list(tmp_path.iterdir()) == []           # nothing read or written


@pytest.mark.parametrize('options', [
    {'users': ['u2']}, {'users': None, 'groups': ['other']},
    {'users': ['u2'], 'groups': ['other']}])
def test_other_users_may_not_run_the_action(env, tmp_path, members, options):
    """Checked here too: only NOMAD's HTTP API checks it, not start_action
    called by other code."""
    env(tmp_path, **options)
    with pytest.raises(ApplicationError, match='not allowed') as e:
        start(user='u1')
    assert e.value.type == 'RunConfigError' and e.value.non_retryable
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('options', [
    {'users': ['u1']}, {'users': None, 'groups': ['team']},
    {'users': ['u2'], 'groups': ['team']}, {'users': None, 'groups': ['all']}])
def test_selected_users_may_run_the_action(env, tmp_path, members, options):
    env(tmp_path, **options)
    assert start(user='u1').n_chunks == 2


def test_a_user_removed_from_the_list_cannot_resume(env, tmp_path):
    env(tmp_path)
    start(user='u1')
    before = tree(tmp_path)
    env(tmp_path, users=['u2'])
    with pytest.raises(ApplicationError, match='not allowed'):
        A.prepare_run(PrepareRunInput(
            run_id=RUN,
            workflow_input=MaterialsWorkflowInput(user_id='u1', resume_run_id=RUN)))
    assert tree(tmp_path) == before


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
    # crash: the group upload was created, upload.json not written yet (or
    # another run created it)
    uploads.create(GROUP, 'u1', 'x')
    res = A.create_upload(CreateUploadInput(run_id=RUN))
    assert res.n_uploads == 1 and res.n_created == 0
    assert uploads.created == [GROUP]  # only the "crashed" one
    assert A.create_upload(CreateUploadInput(run_id=RUN)).n_created == 0


def _entries_written(n_chunks):
    A.compute_neighbors(ComputeNeighborsInput(run_id=RUN))
    A.compute_graph_stats(ComputeGraphStatsInput(run_id=RUN))
    A.create_upload(CreateUploadInput(run_id=RUN))
    for i in range(n_chunks):
        A.build_entries_chunk(BuildEntriesChunkInput(run_id=RUN, chunk_index=i))


def _finish_processing():
    status = A.start_processing(StartProcessingInput(run_id=RUN))
    while not status.done:
        status = A.get_processing_status(GetProcessingStatusInput(run_id=RUN))
    return A.finalize_run(FinalizeRunInput(run_id=RUN))


@pytest.mark.parametrize('nomad_got_it', [False, True])
def test_a_crash_around_the_processing_request_sends_the_group_once(
        env, tmp_path, monkeypatch, nomad_got_it):
    """The worker dies while asking NOMAD to process a group: before NOMAD
    got the request (the retry sends it), or after (the retry only notes
    that it started). Either way NOMAD processes the group exactly once."""
    uploads = env(tmp_path, polls=2)
    out = start()
    materials_phase(out.n_chunks)
    _entries_written(out.n_chunks)
    real = uploads.update_and_process

    def crash(*args):
        if nomad_got_it:
            real(*args)
        monkeypatch.setattr(uploads, 'update_and_process', real)
        raise RuntimeError('worker killed')

    monkeypatch.setattr(uploads, 'update_and_process', crash)
    with pytest.raises(RuntimeError, match='worker killed'):
        A.start_processing(StartProcessingInput(run_id=RUN))
    st = json.loads(run_dir(tmp_path).group_processing_file(0).read_text())
    assert st['requested'] and 'started' not in st
    result = _finish_processing()
    assert uploads.processed == [GROUP]
    assert result.n_sent == 2 and result.n_failures == 0
    assert sorted(uploads.uploads[GROUP]['files']) == ['Q/Q.archive.json',
                                                       'R/R.archive.json']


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
    assert uploads.processed == [GROUP]
    # crash after processing started, before processing.json: not again
    run_dir(tmp_path).processing_file.unlink()
    A.start_processing(StartProcessingInput(run_id=RUN))
    assert uploads.processed == [GROUP]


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
            'compute_graph_stats',
            'create_upload',
            'build_entries_chunk',
            'start_group_processing',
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
                    user_id='u2', resume_run_id=RUN
                ),
            ),
        )
    assert e.value.non_retryable and e.value.type == 'RunConfigError'


def test_a_hanging_material_times_out_and_the_chunk_completes(
    env, tmp_path, monkeypatch
):
    """Q and R in one chunk; R's computation never ends. Its worker process
    is killed after material_timeout_s, R is a failure (stage compute), Q is
    computed and gets its entry. (The timeout also covers the first task's
    lazy imports in a new worker: a few seconds on a loaded CI machine.)"""
    import time

    from nomad_fakes import HangingCalc

    env(tmp_path, chunk_size=2, compute_processes=1, material_timeout_s=20)
    monkeypatch.setattr(A, 'MAKE_CALC', HangingCalc)
    t0 = time.monotonic()
    out = start()
    assert out.n_chunks == 1
    materials_phase(1)
    assert time.monotonic() - t0 < 60
    done = json.loads(run_dir(tmp_path).compute_done(0).read_text())
    assert done['with_record'] == ['Q'] and done['n_materials'] == 1
    result = rest(1)
    failures = [
        json.loads(x) for x in run_dir(tmp_path).all_failures.read_text().splitlines()
    ]
    assert {(f['material_id'], f['stage'], f['reason']) for f in failures} == {
        ('R', 'compute', 'timeout after 20 s')
    }
    assert result.n_entries == 1 and result.n_failures == 1
    assert sorted(archives(tmp_path)) == ['group-00000/Q/Q.archive.json']


def test_compute_runs_in_worker_processes(env, tmp_path):
    """The default (compute_processes=1) uses the pool too: MatID (material
    R) runs there, on the main thread of the worker."""
    env(tmp_path, chunk_size=2)
    out = start()
    materials_phase(out.n_chunks)
    done = json.loads(run_dir(tmp_path).compute_done(0).read_text())
    assert done['with_record'] == ['Q', 'R'] and done['n_failures'] == 0


def test_entries_nomad_failed_to_process_are_failures(env, tmp_path):
    """The upload is processed, but one entry fails (e.g. normalize rejects
    it): finalize_run lists it (stage processing) and counts it."""
    uploads = env(tmp_path)
    uploads.failing = {'R/R.archive.json'}
    out = run_all(tmp_path)
    assert out.n_entries == 2 and out.n_failed_entries == 1 and out.n_failures == 1
    rd = run_dir(tmp_path)
    failures = [json.loads(x) for x in rd.all_failures.read_text().splitlines()]
    assert failures == [
        {
            'material_id': 'R',
            'entry_id': 'E-R/R.archive.json',
            'stage': 'processing',
            'reason': 'MaterialsEntry.normalize: no formula',
        }
    ]
    result = json.loads(rd.result_file.read_text())
    assert result['output']['n_failed_entries'] == 1
    assert result['processing']['n_failed_entries'] == 1


def test_structure_check_problems_are_counted_not_failures(env, tmp_path, monkeypatch):
    """An entry whose resolved structure fails normalize's checks is built
    and uploaded; result.json counts it with its reasons."""
    from nomad_materials.data_processing.materials_db import entries as E

    real = E.resolved_structure

    def broken_for_r(record):
        rs = real(record)
        if record['material_id'] == 'R':
            rs.check_problems = ['space group number 0 not in 1..230']
        return rs

    monkeypatch.setattr(E, 'resolved_structure', broken_for_r)
    env(tmp_path)
    out = run_all(tmp_path)
    assert out.n_entries == 2 and out.n_failures == 0
    checks = json.loads(run_dir(tmp_path).result_file.read_text())['structure_checks']
    assert checks == {
        'n_entries_with_problems': 1,
        'by_reason': {'space group number': 1},
        'entries': {'R': ['space group number 0 not in 1..230']},
    }


def test_the_source_folder_is_never_written(env, tmp_path, monkeypatch):
    """A whole run reads a local download folder that is write-protected and
    leaves every file of it as it was (only the run directory, the stores
    and the run's own upload are written)."""
    import hashlib
    import os
    import stat

    from nomad_fakes import FakeClient

    from nomad_materials.data_processing.materials_db.download import download
    from nomad_materials.data_processing.materials_db.local_source import (
        LocalArchiveSource,
        prune,
    )

    class API(FakeClient):
        def fetch_archives(self, ids, required=None, **_):
            return [
                {'entry_id': h['entry_id'], 'archive': prune(h['archive'], required)}
                for h in super().fetch_archives(ids)
            ]

    source = tmp_path / 'source'
    download(
        API(),
        source,
        ['Q', 'R'],
        max_per_material=5,
        api='https://fake/api',
        log=lambda m: None,
    )

    def snapshot():
        return {
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob('*'))
            if p.is_file()
        }

    before = snapshot()
    paths = [source, *source.rglob('*')]
    for p in paths:
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        uploads = env(tmp_path)
        monkeypatch.setattr(
            A, 'make_client', lambda ro, cfg, ep: LocalArchiveSource(source)
        )
        out = run_all(tmp_path)
    finally:
        for p in paths:
            p.chmod(p.stat().st_mode | stat.S_IWUSR)
    assert out.n_entries == 2
    assert snapshot() == before
    assert not any(p.name.startswith('.') for p in source.rglob('*'))  # no tmp files
    assert uploads.created == [GROUP] == uploads.processed
    assert os.access(source, os.R_OK)


@pytest.mark.parametrize('elapsed, wait', [
    (5, 2.0),          # just started: the shortest wait
    (100, 10.0),       # a tenth of the time so far
    (3600, 30.0),      # long processing: at most poll_interval_s
])
def test_status_checks_wait_a_tenth_of_the_processing_time(
        env, tmp_path, monkeypatch, elapsed, wait):
    env(tmp_path)
    ep = A.load_options()
    monkeypatch.setattr(A.time, 'time', lambda: 1000.0 + elapsed)
    assert A._next_wait({'started_epoch': 1000.0}, ep) == wait
    # a run started before started_epoch existed: the longest wait
    assert A._next_wait({}, ep) == ep.poll_interval_s


# --------------------------------------------------------------------------- #
# upload groups
# --------------------------------------------------------------------------- #
def test_a_second_run_sends_only_what_changed(env, tmp_path):
    """The same materials again: every file equals the one in the upload
    (unchanged neighbour lists keep their knn_built), so nothing is sent
    and NOMAD processes nothing; the entries stay."""
    uploads = env(tmp_path)
    run_all(tmp_path)
    files = dict(uploads.uploads[GROUP]['files'])
    out = run_all(tmp_path, run='run-2')
    assert out.n_entries == 2 and out.n_sent == 0 and out.n_deleted == 0
    assert uploads.processed == [GROUP]                  # the first run only
    assert uploads.uploads[GROUP]['files'] == files
    st = json.loads(run_dir(tmp_path, 'run-2').group_processing_file(0).read_text())
    assert st['n_unchanged'] == 2 and st['finished'] and 'started' not in st


def test_a_changed_entry_is_the_only_one_sent(env, tmp_path, monkeypatch):
    from nomad_materials.data_processing.materials_db import entries as E

    uploads = env(tmp_path)
    run_all(tmp_path)
    real = E.EntryBuilder._describe

    def describe(mid, *a):
        return real(mid, *a) + (' Changed.' if mid == 'R' else '')

    monkeypatch.setattr(E.EntryBuilder, '_describe', staticmethod(describe))
    out = run_all(tmp_path, run='run-2')
    assert out.n_sent == 1
    assert uploads.sent[-1] == (GROUP, ['R/R.archive.json'], [])


def test_removed_materials_are_deleted_from_their_upload(env, tmp_path, monkeypatch):
    """A material the pruning removes (its NOMAD entries are gone) loses its
    entry: its folder is deleted from its upload group."""
    from nomad_materials.data_processing.materials_db import runner

    uploads = env(tmp_path)
    run_all(tmp_path)
    real = runner.prune

    def prune(*args, removed=None, **kw):
        removed.add('R')
        return real(*args, removed=removed, **kw)

    monkeypatch.setattr(runner, 'prune', prune)
    out = run_all(tmp_path, ids=['Q'], run='run-2')
    assert out.n_deleted == 1 and out.n_sent == 0
    assert uploads.sent[-1] == (GROUP, [], ['R'])
    assert sorted(uploads.uploads[GROUP]['files']) == ['Q/Q.archive.json']


def test_a_group_goes_to_nomad_once_its_chunks_are_written(env, tmp_path):
    """Q and R in different groups, one chunk each: after chunk 0 is
    written, start_group_processing sends Q's group while R's waits for
    chunk 1."""
    from nomad_materials.actions.materials.models import StartGroupProcessingInput
    from nomad_materials.actions.materials.run_state import group_of

    n = 8
    assert group_of('Q', n) != group_of('R', n)
    uploads = env(tmp_path, upload_groups=n)
    out = start()
    materials_phase(out.n_chunks)
    A.compute_neighbors(ComputeNeighborsInput(run_id=RUN))
    A.compute_graph_stats(ComputeGraphStatsInput(run_id=RUN))
    A.create_upload(CreateUploadInput(run_id=RUN))
    assert len(uploads.created) == 2
    q_group, r_group = (group_upload_id('materials', n, group_of(m, n))
                        for m in ('Q', 'R'))
    # chunks are sorted by group: the first chunk holds the first group
    first = q_group if group_of('Q', n) < group_of('R', n) else r_group
    A.build_entries_chunk(BuildEntriesChunkInput(run_id=RUN, chunk_index=0))
    A.start_group_processing(StartGroupProcessingInput(run_id=RUN))
    assert uploads.processed == [first]
    A.build_entries_chunk(BuildEntriesChunkInput(run_id=RUN, chunk_index=1))
    status = A.start_processing(StartProcessingInput(run_id=RUN))
    while not status.done:
        status = A.get_processing_status(GetProcessingStatusInput(run_id=RUN))
    assert sorted(uploads.processed) == sorted([q_group, r_group])
    result = A.finalize_run(FinalizeRunInput(run_id=RUN))
    assert result.n_sent == 2 and sorted(result.upload_ids) == sorted(uploads.processed)


def test_a_group_another_run_processes_waits(env, tmp_path):
    """While NOMAD processes the group's upload for someone else, the group
    is not sent; it is once that processing has ended."""
    uploads = env(tmp_path)
    out = start()
    materials_phase(out.n_chunks)
    A.compute_neighbors(ComputeNeighborsInput(run_id=RUN))
    A.compute_graph_stats(ComputeGraphStatsInput(run_id=RUN))
    A.create_upload(CreateUploadInput(run_id=RUN))
    for i in range(out.n_chunks):
        A.build_entries_chunk(BuildEntriesChunkInput(run_id=RUN, chunk_index=i))
    uploads.uploads[GROUP].update(processing=True, polls=1)   # someone else's
    status = A.start_processing(StartProcessingInput(run_id=RUN))
    assert not status.done and uploads.processed == []
    while not status.done:
        status = A.get_processing_status(GetProcessingStatusInput(run_id=RUN))
    assert uploads.processed == [GROUP]
