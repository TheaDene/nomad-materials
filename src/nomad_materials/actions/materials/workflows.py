"""Workflow of the materials action (ACTION_PLAN.md step 6): orchestration
only. Runs in Temporal's workflow sandbox, so it is deterministic and
imports nothing heavy; all I/O and computation happens in activities.py.

    prepare_run                      new run, or where a resumed run goes on
    materials   fetch_chunk          one chunk at a time (shared disk)
                compute_chunk        up to max_parallel chunks at once, the
                                     next fetch overlapping with them
    neighbors   compute_neighbors    with the option graph_stats: of ALL
                                     materials in the stores
    graph_stats compute_graph_stats  (skipped without the option)
    entries     create_upload        once: the run's upload groups (also
                                     records the entry ids)
                build_entries_chunk  up to max_parallel chunks at once;
                start_group_processing
                                     after each: the upload groups whose
                                     entries are all written go to NOMAD
    processing  start_processing     then get_processing_status (starting
                                     the remaining groups) until every
                                     group is processed, after the wait the
                                     last check returned (a tenth of the
                                     processing time so far, within
                                     poll_min_interval_s and poll_interval_s)
    finalize    finalize_run

All state is on disk (the run directory), so the history stays small:
after ``chunks_per_history`` chunks, or MAX_POLLS_PER_HISTORY status polls,
the workflow continues as new with ``resume_run_id`` only, and prepare_run
tells where to go on. A run that failed (attempts exhausted) is resumed by
starting the action again with its run id.
"""
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    from nomad_materials.actions.materials import activities as act
    from nomad_materials.actions.materials.models import (
        BuildEntriesChunkInput,
        ComputeChunkInput,
        ComputeGraphStatsInput,
        ComputeNeighborsInput,
        CreateUploadInput,
        FetchChunkInput,
        FinalizeRunInput,
        GetProcessingStatusInput,
        MaterialsWorkflowInput,
        MaterialsWorkflowOutput,
        PrepareRunInput,
        ScheduleOptions,
        StartGroupProcessingInput,
        StartProcessingInput,
    )

# Temporal workflow type name: the action's entry point id, so that it cannot
# collide with another plugin's workflow
WORKFLOW_NAME = 'nomad_materials.actions.materials:materials_action'

# status polls before the workflow continues as new (each poll adds an
# activity and a timer to the history)
MAX_POLLS_PER_HISTORY = 200
# activities that do no chunk of work: bookkeeping, upload calls
SHORT_TIMEOUT = timedelta(minutes=10)
NON_RETRYABLE = ['RunConfigError']


def retry_policy(s: ScheduleOptions) -> RetryPolicy:
    return RetryPolicy(
        initial_interval=timedelta(seconds=s.retry_initial_interval_s),
        backoff_coefficient=2.0,
        maximum_interval=timedelta(seconds=s.retry_max_interval_s),
        maximum_attempts=s.max_attempts,
        non_retryable_error_types=NON_RETRYABLE,
    )


def activity_options(s: ScheduleOptions, *, short: bool = False) -> dict:
    """Timeouts and retries of one activity call. A long activity may wait
    out the API's rate limits (rate_limit_max_wait_s, which the entry point
    keeps at most half of activity_timeout_s) and heartbeats meanwhile."""
    return {
        'start_to_close_timeout': (
            SHORT_TIMEOUT if short else timedelta(seconds=s.activity_timeout_s)
        ),
        'heartbeat_timeout': timedelta(seconds=s.heartbeat_timeout_s),
        'retry_policy': retry_policy(s),
    }


# An exception in the workflow code (a bug) fails the run, visibly and
# resumably, instead of Temporal retrying the workflow task forever.
@workflow.defn(name=WORKFLOW_NAME, failure_exception_types=[Exception])
class MaterialsWorkflow:
    @workflow.run
    async def run(self, data: MaterialsWorkflowInput) -> MaterialsWorkflowOutput:
        # a new run gets a deterministic id (recorded in the history)
        run_id = data.resume_run_id or str(workflow.uuid4())
        # the defaults until prepare_run returns the deployment's options
        prep = await workflow.execute_activity(
            act.prepare_run,
            PrepareRunInput(run_id=run_id, workflow_input=data),
            **activity_options(ScheduleOptions()),
        )
        s, n = prep.schedule, prep.n_chunks
        phase, next_chunk, budget = prep.phase, prep.next_chunk, s.chunks_per_history
        workflow.logger.info(
            f'materials run {run_id}: {"resumed" if prep.resumed else "started"} '
            f'at {phase}, chunk {next_chunk} of {n}'
        )

        if phase == 'materials':
            next_chunk, budget = await self._materials(run_id, next_chunk, n, budget, s)
            if next_chunk < n:
                self._continue(data, run_id)
            phase, next_chunk = 'neighbors', 0
        if phase == 'neighbors':
            await workflow.execute_activity(
                act.compute_neighbors,
                ComputeNeighborsInput(run_id=run_id),
                **activity_options(s),
            )
            phase, next_chunk = 'graph_stats', 0
        if phase == 'graph_stats':
            await workflow.execute_activity(
                act.compute_graph_stats,
                ComputeGraphStatsInput(run_id=run_id),
                **activity_options(s),
            )
            phase, next_chunk = 'entries', 0
        if phase == 'entries':
            await workflow.execute_activity(
                act.create_upload,
                CreateUploadInput(run_id=run_id),
                **activity_options(s, short=True),
            )

            async def start_groups():
                await workflow.execute_activity(
                    act.start_group_processing,
                    StartGroupProcessingInput(run_id=run_id),
                    **activity_options(s),
                )
            next_chunk, budget = await self._chunks(
                act.build_entries_chunk, BuildEntriesChunkInput, run_id,
                next_chunk, n, budget, s, after=start_groups)
            if next_chunk < n:
                self._continue(data, run_id)
            phase = 'processing'
        failed = None
        if phase == 'processing':
            # these compare and send whole upload groups: long timeouts
            status = await workflow.execute_activity(
                act.start_processing,
                StartProcessingInput(run_id=run_id),
                **activity_options(s),
            )
            polls = 0
            while not status.done:
                if polls >= MAX_POLLS_PER_HISTORY:
                    self._continue(data, run_id)
                await workflow.sleep(timedelta(
                    seconds=status.wait_s or s.poll_interval_s))
                status = await workflow.execute_activity(
                    act.get_processing_status,
                    GetProcessingStatusInput(run_id=run_id),
                    **activity_options(s),
                )
                polls += 1
            failed = status.message if status.failed else None
        output: MaterialsWorkflowOutput = await workflow.execute_activity(
            act.finalize_run,
            FinalizeRunInput(run_id=run_id),
            **activity_options(s, short=True),
        )
        if failed is not None:
            # result.json is written; the action is reported as failed
            raise ApplicationError(
                f'upload processing of run {run_id} failed: {failed}',
                type='UploadProcessingFailed', non_retryable=True)
        return output

    async def _materials(self, run_id, start, n, budget, s):
        """fetch_chunk one chunk at a time; compute_chunk of the fetched
        chunks up to max_parallel at once, overlapping with the next fetch.
        Returns (next chunk, budget left), with all started work finished."""
        pending: list = []
        i = start
        try:
            while i < n and budget > 0:
                await workflow.execute_activity(
                    act.fetch_chunk,
                    FetchChunkInput(run_id=run_id, chunk_index=i),
                    **activity_options(s),
                )
                pending = await self._limit(pending, s.max_parallel - 1)
                pending.append(workflow.start_activity(
                    act.compute_chunk,
                    ComputeChunkInput(run_id=run_id, chunk_index=i),
                    **activity_options(s),
                ))
                i, budget = i + 1, budget - 1
            await self._limit(pending, 0)
        except BaseException:
            for handle in pending:
                handle.cancel()
            raise
        return i, budget

    async def _chunks(self, activity, model, run_id, start, n, budget, s,
                      after=None):
        """``activity`` for the chunks from ``start``, up to max_parallel at
        once; ``after()`` (if given) whenever some of them have finished.
        Returns (next chunk, budget left), all started work finished."""
        pending: list = []
        i = start

        async def settle(at_most: int):
            nonlocal pending
            before = len(pending)
            pending = await self._limit(pending, at_most)
            if after is not None and len(pending) < before:
                await after()
        try:
            while i < n and budget > 0:
                await settle(s.max_parallel - 1)
                pending.append(workflow.start_activity(
                    activity, model(run_id=run_id, chunk_index=i),
                    **activity_options(s)))
                i, budget = i + 1, budget - 1
            await settle(0)
        except BaseException:
            for handle in pending:
                handle.cancel()
            raise
        return i, budget

    @staticmethod
    async def _limit(pending: list, at_most: int) -> list:
        """Wait until at most ``at_most`` of ``pending`` still run; a failed
        one fails the workflow (its retries are exhausted by then).
        workflow.wait keeps the order (lists), so replays are identical."""
        while len(pending) > at_most:
            done, pending = await workflow.wait(pending, return_when='FIRST_COMPLETED')
            for handle in done:
                handle.result()
        return list(pending)

    @staticmethod
    def _continue(data: MaterialsWorkflowInput, run_id: str):
        """Continue as new with the run id only (no material_ids in the
        history); prepare_run reads where the run goes on."""
        workflow.continue_as_new(
            MaterialsWorkflowInput(user_id=data.user_id, resume_run_id=run_id))
