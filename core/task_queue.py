from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger("faceforge")


class TaskStatus(Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class SwapTask:
    task_id: str
    label: str
    fn: Callable[..., Any]
    args: tuple = ()
    kwargs: dict = None
    status: TaskStatus = TaskStatus.QUEUED
    progress: str = ""
    result: Any = None
    error: str = ""
    created_at: float = None
    started_at: float = None
    finished_at: float = None

    def __post_init__(self) -> None:
        if self.kwargs is None:
            self.kwargs = {}
        if self.created_at is None:
            self.created_at = time.time()

    def duration_str(self) -> str:
        if self.started_at is None:
            return "not started"
        end = self.finished_at or time.time()
        secs = int(end - self.started_at)
        m, s = divmod(secs, 60)
        return f"{m}m {s}s"


class TaskQueue:
    """
    Single-worker queue. One task runs at a time.
    Thread-safe. Designed to be a singleton in app.py.
    """

    def __init__(self) -> None:
        self._queue: list[SwapTask] = []
        self._lock = threading.Lock()
        self._cancel_current = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._on_update: Callable[[], None] | None = None

    def set_update_callback(self, fn: Callable[[], None] | None) -> None:
        """app.py registers a callback here to refresh the UI"""
        self._on_update = fn

    def _notify(self) -> None:
        if self._on_update:
            try:
                self._on_update()
            except Exception:
                pass

    def add_task(self, label: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
        """
        Add a task to the queue.
        Returns task_id so caller can reference it.
        """
        task = SwapTask(
            task_id=str(uuid.uuid4())[:8],
            label=label,
            fn=fn,
            args=args,
            kwargs=kwargs,
        )
        with self._lock:
            self._queue.append(task)
        logger.info("Task queued: %s — %s", task.task_id, label)
        self._notify()
        self._ensure_worker_running()
        return task.task_id

    def cancel_current(self) -> None:
        """
        Stop the currently running task gracefully.
        Sets the cancel event that the swap loop checks every frame.
        Task is marked CANCELLED, queue continues with next task.
        """
        self._cancel_current.set()
        logger.info("Cancel requested for current task")

    def remove_queued(self, task_id: str) -> bool:
        """
        Remove a task that is still in QUEUED state (not yet running).
        Cannot remove a RUNNING task — use cancel_current() for that.
        """
        with self._lock:
            for task in self._queue:
                if task.task_id == task_id and task.status == TaskStatus.QUEUED:
                    task.status = TaskStatus.CANCELLED
                    logger.info("Queued task removed: %s", task_id)
                    self._notify()
                    return True
        return False

    def cancel_all_queued(self) -> None:
        """
        Cancel all tasks that are still waiting (not running).
        Running task is NOT stopped — use cancel_current() for that.
        """
        with self._lock:
            for task in self._queue:
                if task.status == TaskStatus.QUEUED:
                    task.status = TaskStatus.CANCELLED
        logger.info("All queued tasks cancelled")
        self._notify()

    def clear_completed(self) -> None:
        """Remove DONE, FAILED, CANCELLED tasks from the queue so the list does not grow forever."""
        with self._lock:
            self._queue = [t for t in self._queue if t.status not in (TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.CANCELLED)]
        self._notify()

    def get_snapshot(self) -> list[SwapTask]:
        """Return a copy of the task list for UI rendering"""
        with self._lock:
            return list(self._queue)

    def get_cancel_event(self) -> threading.Event:
        """
        Pass this event into the swap processing function.
        The frame loop must check cancel_event.is_set() every frame
        and return early if True.
        """
        return self._cancel_current

    def _ensure_worker_running(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name="faceforge-queue-worker",
            )
            self._worker_thread.start()

    def _worker_loop(self) -> None:
        """Runs in background thread. Processes tasks one at a time."""
        while True:
            task = self._get_next_queued()
            if task is None:
                time.sleep(0.5)
                task = self._get_next_queued()
                if task is None:
                    break

            self._cancel_current.clear()

            task.status = TaskStatus.RUNNING
            task.started_at = time.time()
            logger.info("Task started: %s — %s", task.task_id, task.label)
            self._notify()

            try:
                result = task.fn(
                    *task.args,
                    cancel_event=self._cancel_current,
                    progress_callback=lambda msg: self._update_progress(task, msg),
                    **task.kwargs,
                )

                if self._cancel_current.is_set():
                    task.status = TaskStatus.CANCELLED
                    task.progress = "Cancelled"
                    logger.info("Task cancelled: %s", task.task_id)
                else:
                    task.status = TaskStatus.DONE
                    task.result = result
                    task.progress = "Complete"
                    logger.info("Task done: %s", task.task_id)

            except Exception as e:
                task.status = TaskStatus.FAILED
                task.error = str(e)
                task.progress = f"Failed: {e}"
                logger.error("Task failed: %s — %s", task.task_id, e)

            finally:
                task.finished_at = time.time()
                self._notify()

    def _get_next_queued(self) -> SwapTask | None:
        with self._lock:
            for task in self._queue:
                if task.status == TaskStatus.QUEUED:
                    return task
        return None

    def _update_progress(self, task: SwapTask, msg: str) -> None:
        task.progress = msg
        self._notify()


task_queue = TaskQueue()
