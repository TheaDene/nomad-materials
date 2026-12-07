"""A pool of worker processes with a timeout per task.

``concurrent.futures.ProcessPoolExecutor`` cannot stop a task that runs too
long: a running future cannot be cancelled, and killing one of its processes
breaks the whole pool. Here every worker is a long-lived ``spawn`` process
with its own pipe; it runs one task at a time on its MAIN thread (so MatID's
SIGSEGV handler can be registered). A task that runs longer than
``timeout_s`` gets its worker killed and replaced, and is reported as timed
out; a worker that dies (e.g. a segfault in spglib) is reported likewise.
The other tasks go on.

The parent only sends tasks, waits on the pipes and collects results, so a
Temporal activity thread using the pool stays responsive (its heartbeats run
in another thread).
"""
from __future__ import annotations

import multiprocessing as mp
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from multiprocessing.connection import wait


@dataclass
class TaskResult:
    task: object
    ok: bool
    value: object = None          # fn's result when ok
    error: str = ""               # why not
    timed_out: bool = False
    seconds: float = 0.0


READY = "ready"


def _worker(conn, initializer, initargs):
    if initializer is not None:
        initializer(*initargs)
    conn.send(READY)            # imports and initializer done: tasks may come
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        fn, task = msg
        try:
            conn.send((True, fn(task)))
        except BaseException as exc:  # noqa: BLE001  (reported, never raised)
            conn.send((False, f"{type(exc).__name__}: {exc}"[:2000]))


class _Worker:
    def __init__(self, ctx, initializer, initargs):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, initializer, initargs),
                                daemon=True)
        self.proc.start()
        child.close()
        self.task = None
        self.ready = False
        self.started = time.monotonic()      # startup, then the current task

    def kill(self):
        self.proc.kill()
        self.proc.join(5)
        self.conn.close()

    def stop(self):
        try:
            self.conn.send(None)
        except (OSError, BrokenPipeError):
            pass
        self.proc.join(5)
        if self.proc.is_alive():
            self.kill()


class TimeoutPool:
    """``n`` worker processes; ``initializer(*initargs)`` runs once in each
    (e.g. building the MBTR calculator). Use as a context manager."""

    def __init__(self, n: int, *, initializer: Callable | None = None,
                 initargs: tuple = (), timeout_s: float | None = None,
                 startup_timeout_s: float = 600.0, poll_s: float = 0.5):
        self.n = max(1, int(n))
        self.initializer, self.initargs = initializer, initargs
        self.timeout_s = timeout_s            # per task, from when it is sent
        self.startup_timeout_s = startup_timeout_s   # imports + initializer
        self.poll_s = poll_s
        self._ctx = mp.get_context("spawn")
        self._workers: list[_Worker] = []
        self.n_replaced = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        for w in self._workers:
            w.stop()
        self._workers = []

    def _new_worker(self) -> _Worker:
        return _Worker(self._ctx, self.initializer, self.initargs)

    def run(self, fn: Callable, tasks: Iterable) -> Iterator[TaskResult]:
        """``fn(task)`` for every task (``fn`` and tasks picklable, ``fn``
        importable). Yields a TaskResult per task as they finish. A task's
        timeout counts from when it is sent to a worker that has started
        (imports and initializer done)."""
        queue = deque(tasks)
        while len(self._workers) < min(self.n, len(queue)):
            self._workers.append(self._new_worker())
        while queue or any(w.task is not None for w in self._workers):
            for w in self._workers:
                if w.ready and w.task is None and queue:
                    w.task, w.started = queue.popleft(), time.monotonic()
                    w.conn.send((fn, w.task))
            listening = {w.conn: w for w in self._workers
                         if w.task is not None or not w.ready}
            for conn in wait(list(listening), timeout=self.poll_s):
                w = listening[conn]
                seconds = time.monotonic() - w.started
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    w.proc.join(5)                   # reap it: its exit code
                    reason = f"worker process died (exit code {w.proc.exitcode})"
                    if w.task is None:               # died while starting
                        raise RuntimeError(f"{reason} while starting") from None
                    yield self._replace(w, reason, seconds)
                    continue
                if msg == READY:
                    w.ready = True
                    continue
                ok, value = msg
                task, w.task = w.task, None
                yield (TaskResult(task, True, value, seconds=seconds) if ok else
                       TaskResult(task, False, error=value, seconds=seconds))
            now = time.monotonic()
            for w in list(self._workers):
                if not w.ready and now - w.started > self.startup_timeout_s:
                    raise RuntimeError(f"worker process did not start within "
                                       f"{self.startup_timeout_s:g} s")
                if (self.timeout_s and w.ready and w.task is not None
                        and now - w.started > self.timeout_s):
                    yield self._replace(w, f"timeout after {self.timeout_s:g} s",
                                        now - w.started, timed_out=True)

    def _replace(self, w: _Worker, error: str, seconds: float,
                 timed_out: bool = False) -> TaskResult:
        task = w.task
        w.kill()
        self._workers[self._workers.index(w)] = self._new_worker()
        self.n_replaced += 1
        return TaskResult(task, False, error=error, timed_out=timed_out,
                          seconds=seconds)
