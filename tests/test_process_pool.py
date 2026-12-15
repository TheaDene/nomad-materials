"""process_pool.TimeoutPool: worker processes with a timeout per task."""

import pytest
from nomad_fakes import pool_task

from nomad_materials.data_processing.materials_db.process_pool import TimeoutPool

pytestmark = pytest.mark.slow  # worker processes / Temporal test server


def run(tasks, **kw):
    with TimeoutPool(2, **kw) as pool:
        out = {r.task: r for r in pool.run(pool_task, tasks)}
        return out, pool.n_replaced


def test_results_errors_timeouts_and_dead_workers():
    tasks = [('ok', 1), ('sleep', 60), ('raise',), ('die',), ('ok', 5)]
    out, replaced = run(tasks, timeout_s=3)
    assert out[('ok', 1)].ok and out[('ok', 1)].value == 2
    assert out[('ok', 5)].value == 10
    assert not out[('sleep', 60)].ok and out[('sleep', 60)].timed_out
    assert out[('sleep', 60)].error == 'timeout after 3 s'
    assert out[('raise',)].error == 'ValueError: bad task'
    assert out[('die',)].error == 'worker process died (exit code 3)'
    assert replaced == 2  # the hung one and the dead one


def test_tasks_run_on_the_main_thread_of_their_process():
    """MatID's SIGSEGV handler needs the main thread."""
    out, _ = run([('main',)])
    assert out[('main',)].ok and out[('main',)].value is True


def test_matid_works_in_a_worker_process():
    from nomad_fakes import A_SI  # noqa: F401  (tests dir importable there)

    with TimeoutPool(1) as pool:
        (res,) = list(pool.run(_matid_space_group, [5.43]))
    assert res.ok and res.value == 227


def _matid_space_group(a):
    from ase.build import bulk

    from nomad_materials.data_processing.materials_db.material_ids import (
        symmetry_analyzer,
    )

    return symmetry_analyzer(bulk('Si', 'diamond', a=a)).get_space_group_number()


def test_missing_rows_of_unchanged_materials_are_computed_in_the_workers(
    tmp_path, monkeypatch
):
    """Q and R unchanged (same entries) but their MBTR rows are gone: both
    rows are computed in the worker processes, never in this one; R's
    computation hangs, times out and is a failure, Q gets its row."""
    import os
    import shutil

    from nomad_fakes import ChildOnlyCalc, FakeCalc, FakeClient

    from nomad_materials.data_processing.materials_db import mbtr as M
    from nomad_materials.data_processing.materials_db.layout import MaterialsRoot
    from nomad_materials.data_processing.materials_db.pipeline import process_materials
    from nomad_materials.data_processing.materials_db.timing import PipelineTimer

    monkeypatch.setattr(M, 'dscribe_version', lambda: 'test')
    root = MaterialsRoot(tmp_path / 'stores')
    first = process_materials(
        FakeClient(),
        ['Q', 'R'],
        root,
        work=tmp_path / 'w',
        make_calc=FakeCalc,
        log=lambda m: None,
    )
    assert first['with_mbtr'] == ['Q', 'R']
    shutil.rmtree(root.features(FakeCalc(['Si'])).root)  # rows lost

    monkeypatch.setenv('MBTR_PARENT_PID', str(os.getpid()))
    timer = PipelineTimer()
    report = process_materials(
        FakeClient(),
        ['Q', 'R'],
        root,
        work=tmp_path / 'w',
        make_calc=ChildOnlyCalc,
        log=lambda m: None,
        warn=lambda m: None,
        timer=timer,
        processes=1,
        material_timeout_s=20,
    )
    assert report['n_unchanged'] == 2 and report['n_records_written'] == 0
    assert timer.stage_fields['materials']['n_unchanged_mbtr'] == 2
    assert report['with_mbtr'] == ['Q']
    assert [
        (f['material_id'], f['stage'], f['reason']) for f in report['failures']
    ] == [('R', 'compute', 'timeout after 20 s')]
