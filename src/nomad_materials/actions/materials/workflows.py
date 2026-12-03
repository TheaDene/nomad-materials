"""Workflow of the materials action: orchestration only. Runs in Temporal's
workflow sandbox, so it must be deterministic and import nothing heavy;
all I/O and computation happens in activities.py.

Skeleton (ACTION_PLAN.md step 2): the run fails at once, non-retryably,
until steps 4-6 are implemented.
"""
from temporalio import workflow
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    from nomad_materials.actions.materials.models import (
        MaterialsWorkflowInput,
        MaterialsWorkflowOutput,
    )

# Temporal workflow type name: the action's entry point id, so that it cannot
# collide with another plugin's workflow
WORKFLOW_NAME = 'nomad_materials.actions.materials:materials_action'


@workflow.defn(name=WORKFLOW_NAME)
class MaterialsWorkflow:
    @workflow.run
    async def run(self, data: MaterialsWorkflowInput) -> MaterialsWorkflowOutput:
        raise ApplicationError(
            'The materials action is not implemented yet (ACTION_PLAN.md, '
            'steps 4-6).',
            non_retryable=True,
        )
