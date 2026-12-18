"""The materials workflow on Temporal's time-skipping
test server, with the real activities and the fakes of conftest.py (fake
NOMAD client, MBTR and uploads): the whole chain, parallel chunks,
continue-as-new, polling, non-retryable errors, resuming a failed run."""

import asyncio
import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip('temporalio')
from nomad_fakes import PAT  # noqa: E402
from temporalio.api.enums.v1 import EventType  # noqa: E402
from temporalio.client import WorkflowFailureError  # noqa: E402
from temporalio.contrib.pydantic import pydantic_data_converter  # noqa: E402
from temporalio.exceptions import ApplicationError  # noqa: E402
from temporalio.testing import WorkflowEnvironment  # noqa: E402
from temporalio.worker import UnsandboxedWorkflowRunner, Worker  # noqa: E402

from nomad_materials.actions.materials import activities as A  # noqa: E402
from nomad_materials.actions.materials import workflows as W  # noqa: E402
from nomad_materials.actions.materials.models import (  # noqa: E402
    MaterialsWorkflowInput,
)
from nomad_materials.actions.materials.workflows import (  # noqa: E402
    MaterialsWorkflow,
)

pytestmark = pytest.mark.slow  # worker processes / Temporal test server

QUEUE = 'materials-test'
USER = '00000000-0000-4000-8000-000000000001'


def run_workflow(data, workflow_id='wf-1', extra=None, sandbox=True, number=True):
    """Start the workflow, wait for it; returns (result or exception,
    [history events of every run in the continue-as-new chain])."""

    async def main():
        env = await WorkflowEnvironment.start_time_skipping(
            data_converter=pydantic_data_converter
        )
        try:
            runner = {} if sandbox else {'workflow_runner': UnsandboxedWorkflowRunner()}
            async with Worker(
                env.client,
                task_queue=QUEUE,
                workflows=[MaterialsWorkflow],
                activities=A.ACTIVITIES,
                activity_executor=ThreadPoolExecutor(4),
                **runner,
            ):
                outcome = []
                for i, inp in enumerate([data] + (extra or [])):
                    handle = await env.client.start_workflow(
                        MaterialsWorkflow.run,
                        inp,
                        id=f'{workflow_id}-{i}' if number else workflow_id,
                        task_queue=QUEUE,
                    )
                    try:
                        # a workflow that hangs fails the test instead
                        result = await asyncio.wait_for(handle.result(), 120)
                    except WorkflowFailureError as exc:
                        result = exc
                    events = await _chain_events(env.client, handle)
                    outcome.append((result, events))
                return outcome
        finally:
            await env.shutdown()

    return asyncio.run(main())


async def _chain_events(client, handle):
    """Event types of every run of the continue-as-new chain, oldest first
    (followed through the histories: the test server cannot list runs)."""
    out, run_id = [], handle.first_execution_run_id or handle.result_run_id
    while run_id:
        history = await client.get_workflow_handle(
            handle.id, run_id=run_id
        ).fetch_history()
        events = history.events
        out.append([e.event_type for e in events])
        last = events[-1]
        run_id = (
            last.workflow_execution_continued_as_new_event_attributes.new_execution_run_id
            if last.event_type
            == EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CONTINUED_AS_NEW
            else None
        )
    return out


def inp(**kw):
    kw = {'user_id': 'u1', 'pat': PAT, 'material_ids': ['Q', 'R'], **kw}
    return MaterialsWorkflowInput(max_per_material=5, **kw)


def run_ids(root):
    return sorted(p.name for p in (root / 'materials' / 'runs').iterdir())


def archives(root, run_id):
    d = root / 'materials' / 'runs' / run_id / 'archives'
    return sorted(str(p.relative_to(d)) for p in d.glob('*/*.archive.json'))


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('max_parallel', [1, 2])
def test_whole_run_with_parallel_chunks_and_polling(env, tmp_path, max_parallel):
    uploads = env(tmp_path, polls=3, max_parallel=max_parallel)
    [(out, _)] = run_workflow(inp())
    assert out.n_materials == 2 and out.n_entries == 2 and out.n_failures == 0
    (run_id,) = run_ids(tmp_path)
    assert out.run_id == run_id and [out.upload_id] == uploads.created
    assert archives(tmp_path, run_id) == [
        'Q/Q.archive.json',
        'R/R.archive.json',
    ]
    assert uploads.processed == uploads.created  # processed once


def test_continues_as_new_and_finishes(env, tmp_path):
    env(tmp_path, chunks_per_history=1)
    [(out, events)] = run_workflow(inp())
    assert out.n_entries == 2
    continued = [
        run
        for run in events
        if run[-1] == EventType.EVENT_TYPE_WORKFLOW_EXECUTION_CONTINUED_AS_NEW
    ]
    # 2 chunks of materials, then 2 of entries, 1 per history
    assert len(continued) >= 3 and len(events) == len(continued) + 1


def test_unknown_run_is_not_retried(env, tmp_path):
    env(tmp_path)
    [(err, _)] = run_workflow(
        MaterialsWorkflowInput(user_id='u1', pat=PAT, resume_run_id='nope')
    )
    assert isinstance(err, WorkflowFailureError)
    cause = err.cause.cause  # activity error -> its cause
    assert isinstance(cause, ApplicationError) and cause.type == 'RunConfigError'


def test_failed_run_is_resumed_by_its_run_id(env, tmp_path, monkeypatch):
    from nomad_fakes import FakeClient

    class Broken(FakeClient):
        def fetch_archives(self, ids):
            if any(e.startswith('r') for e in ids):
                raise RuntimeError('NOMAD is down')
            return super().fetch_archives(ids)

    env(tmp_path, max_attempts=1)
    monkeypatch.setattr(A, 'make_client', lambda ro, cfg, ep: Broken())
    [(err, _)] = run_workflow(inp())
    assert isinstance(err, WorkflowFailureError)
    (run_id,) = run_ids(tmp_path)
    monkeypatch.setattr(A, 'make_client', lambda ro, cfg, ep: FakeClient())
    [(out, _)] = run_workflow(
        MaterialsWorkflowInput(user_id='u1', pat=PAT, resume_run_id=run_id),
        workflow_id='wf-2',
    )
    assert out.run_id == run_id and out.n_entries == 2
    assert run_ids(tmp_path) == [run_id]
    assert archives(tmp_path, run_id) == [
        'Q/Q.archive.json',
        'R/R.archive.json',
    ]


def test_a_run_is_named_and_resumed_by_the_id_of_its_action(env, tmp_path, monkeypatch):
    """NOMAD shows <action id>-<user id>-<uuid>: the uuid is the run_id, and
    the whole id can be pasted to resume the run, here after the processing
    of its upload failed. The entries go into the same upload."""
    ids = [f'{W.WORKFLOW_NAME}-{USER}-{uuid.uuid4()}' for _ in range(3)]
    uploads = env(tmp_path, users=[USER])
    uploads.fail = True
    [(err, _)] = run_workflow(inp(user_id=USER), workflow_id=ids[0], number=False)
    assert isinstance(err, WorkflowFailureError)
    assert isinstance(err.cause, ApplicationError)
    assert err.cause.type == 'UploadProcessingFailed'
    run_id = ids[0][-36:]
    assert run_ids(tmp_path) == [run_id]
    result = json.loads(
        (tmp_path / 'materials' / 'runs' / run_id / 'result.json').read_text()
    )
    assert result['processing']['failed'] is True
    uploads.fail = False
    for resumed, action in ((ids[0], ids[1]), (ids[1], ids[2])):
        [(out, _)] = run_workflow(MaterialsWorkflowInput(
            user_id=USER, pat=PAT, resume_run_id=resumed),
            workflow_id=action, number=False)
        assert out.run_id == run_id and out.n_entries == 2
    assert uploads.created == ['upload-1']
    assert uploads.processed == ['upload-1'] * 2         # the failed one, once more


def test_a_bug_in_the_workflow_fails_the_run_instead_of_hanging(
    env, tmp_path, monkeypatch
):
    """failure_exception_types: an error in the workflow code (not in an
    activity) fails the run at once. Without the sandbox, which would import
    its own copy of the workflow module and miss the injected bug."""
    async def broken(pending, at_most):
        raise AttributeError('a bug')

    env(tmp_path)
    monkeypatch.setattr(W.MaterialsWorkflow, '_limit', staticmethod(broken))
    [(err, _)] = run_workflow(inp(), sandbox=False)
    assert isinstance(err, WorkflowFailureError)
    assert 'a bug' in str(err.cause)
