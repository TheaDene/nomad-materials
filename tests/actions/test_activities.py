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
    upload_id_of,
)

pytestmark = pytest.mark.slow  # worker processes / Temporal test server

RUN = 'run-1'
IDS = ['Q', 'R']  # nomad_fakes: Q from the archive, R from MatID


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
    A.compute_graph_stats(ComputeGraphStatsInput(run_id=RUN))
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
    for f in sorted(rd.archives_dir.glob('*/*.archive.json')):
        data = json.loads(f.read_text())['data']
        assert data['knn_graph_built'] == data['knn_built'] == stats['built']
        assert data['knn_in_degree'] == 1  # two materials: each lists the other
        assert data['knn_uniqueness'] and data['knn_has_mutual']
        fields = ('knn_graph_built', 'knn_built', 'knn_mean_similarity')
        assert is_current(SimpleNamespace(**{k: data.get(k) for k in fields}))


def test_without_graph_stats_only_the_runs_lists_are_computed(env, tmp_path):
    env(tmp_path, graph_stats=False)
    run_all(tmp_path)
    rd = run_dir(tmp_path)
    assert not json.loads(rd.neighbors_done.read_text())['full']
    assert json.loads(rd.graph_stats_done.read_text())['skipped']
    for f in sorted(rd.archives_dir.glob('*/*.archive.json')):
        data = json.loads(f.read_text())['data']
        assert data['knn_built'] and 'knn_graph_built' not in data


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
            'compute_graph_stats',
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


def test_a_hanging_material_times_out_and_the_chunk_completes(
    env, tmp_path, monkeypatch
):
    """Q and R in one chunk; R's computation never ends. Its worker process
    is killed after material_timeout_s, R is a failure (stage compute), Q is
    computed and gets its entry."""
    import time

    from nomad_fakes import HangingCalc

    env(tmp_path, chunk_size=2, compute_processes=1, material_timeout_s=3)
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
        ('R', 'compute', 'timeout after 3 s')
    }
    assert result.n_entries == 1 and result.n_failures == 1
    assert sorted(archives(tmp_path)) == ['chunk-00000/Q.archive.json']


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
    uploads.failing = {'chunk-00001/R.archive.json'}
    out = run_all(tmp_path)
    assert out.n_entries == 2 and out.n_failed_entries == 1 and out.n_failures == 1
    rd = run_dir(tmp_path)
    failures = [json.loads(x) for x in rd.all_failures.read_text().splitlines()]
    assert failures == [
        {
            'material_id': 'R',
            'entry_id': 'E-chunk-00001/R.archive.json',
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
    assert uploads.created == [upload_id_of(RUN)] == uploads.processed
    assert os.access(source, os.R_OK)
