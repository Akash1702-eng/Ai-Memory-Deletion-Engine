"""
Thread-safe background job manager for local CPU/GPU training and unlearning.

Allows POST /api/train-model and POST /api/run-unlearning to execute real
PyTorch LoRA fine-tuning and gradient-ascent unlearning asynchronously while
GET .../status returns real-time epoch progress and POST .../cancel halts them.
"""

import threading
import time
from typing import Any, Callable, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_local_jobs: dict[str, dict[str, Any]] = {}
_cancel_events: dict[str, threading.Event] = {}


class LocalJobCancelledError(Exception):
    """Raised cleanly inside a worker when cancelled by the user."""


def is_local_job_active(job_type: str) -> bool:
    """Return True if a local background job of *job_type* is currently running."""
    with _lock:
        job = _local_jobs.get(job_type)
        return bool(job and job.get("status") in ("queued", "running"))


def clear_local_job(job_type: str) -> None:
    """Remove stored local job state."""
    with _lock:
        _local_jobs.pop(job_type, None)
        _cancel_events.pop(job_type, None)


def start_local_job(
    job_type: str,
    worker_fn: Callable[[threading.Event], dict[str, Any]],
    initial_stage: str = "Initializing local PyTorch engine...",
    device_label: str = "local-cpu-engine",
) -> dict[str, Any]:
    """
    Launch *worker_fn(cancel_event)* in a daemon thread and record initial state.

    Returns the immediate job metadata dict expected by API routes/frontend polling.
    """
    cancel_event = threading.Event()
    started_at = time.time()

    initial_state = {
        "job_type": job_type,
        "kernel_slug": device_label,
        "status": "running",
        "has_results": False,
        "results": None,
        "progress_percent": 5,
        "stage_num": 1,
        "stage_text": initial_stage,
        "started_at": started_at,
        "elapsed_seconds": 0.0,
        "message": initial_stage,
    }

    with _lock:
        _cancel_events[job_type] = cancel_event
        _local_jobs[job_type] = dict(initial_state)

    def _runner() -> None:
        try:
            outcome = worker_fn(cancel_event)
            if cancel_event.is_set():
                raise LocalJobCancelledError("Cancelled by user.")
            complete_local_job(
                job_type=job_type,
                results=outcome.get("results", {}),
                message=outcome.get("message", "Local job completed."),
            )
        except LocalJobCancelledError as cancel_exc:
            logger.info("Local %s job cancelled: %s", job_type, cancel_exc)
            with _lock:
                _local_jobs[job_type] = {
                    "job_type": job_type,
                    "kernel_slug": device_label,
                    "status": "cancelled",
                    "has_results": False,
                    "results": None,
                    "progress_percent": 0,
                    "stage_num": 1,
                    "stage_text": "Cancelled by user.",
                    "started_at": started_at,
                    "elapsed_seconds": round(time.time() - started_at, 1),
                    "message": "Cancelled by user.",
                }
        except Exception as exc:
            logger.exception("Local %s job failed: %s", job_type, exc)
            fail_local_job(job_type, str(exc))

    thread = threading.Thread(target=_runner, name=f"local-{job_type}-worker", daemon=True)
    thread.start()

    return {
        "job_type": job_type,
        "kernel_slug": device_label,
        "status": "running",
        "message": initial_stage,
    }


def update_local_job(
    job_type: str,
    progress_percent: Optional[float] = None,
    stage_num: Optional[int] = None,
    stage_text: Optional[str] = None,
) -> None:
    """Update progress metadata for a running local job."""
    with _lock:
        job = _local_jobs.get(job_type)
        if not job or job.get("status") != "running":
            return
        if progress_percent is not None:
            job["progress_percent"] = round(float(progress_percent), 1)
        if stage_num is not None:
            job["stage_num"] = int(stage_num)
        if stage_text is not None:
            job["stage_text"] = stage_text
            job["message"] = stage_text
        job["elapsed_seconds"] = round(time.time() - job.get("started_at", time.time()), 1)


def complete_local_job(job_type: str, results: dict[str, Any], message: str) -> None:
    """Mark a local job as complete with real execution results."""
    with _lock:
        job = _local_jobs.get(job_type, {"job_type": job_type, "kernel_slug": "local-cpu-engine"})
        started = job.get("started_at", time.time())
        job.update({
            "status": "complete",
            "has_results": True,
            "results": results,
            "progress_percent": 100,
            "stage_num": 3,
            "stage_text": message,
            "elapsed_seconds": round(time.time() - started, 1),
            "message": message,
        })
        _local_jobs[job_type] = job


def fail_local_job(job_type: str, error_msg: str) -> None:
    """Mark a local job as failed."""
    with _lock:
        job = _local_jobs.get(job_type, {"job_type": job_type, "kernel_slug": "local-cpu-engine"})
        started = job.get("started_at", time.time())
        job.update({
            "status": "error",
            "has_results": False,
            "results": None,
            "stage_text": error_msg,
            "elapsed_seconds": round(time.time() - started, 1),
            "message": error_msg,
        })
        _local_jobs[job_type] = job


def cancel_local_job(job_type: str) -> dict[str, Any]:
    """Signal a running local job to stop and mark status cancelled."""
    with _lock:
        ev = _cancel_events.get(job_type)
        if ev is not None:
            ev.set()
        job = _local_jobs.get(job_type)
        was_running = bool(job and job.get("status") in ("queued", "running"))
        if job is not None:
            job["status"] = "cancelled"
            job["stage_text"] = "Cancelled by user."
            job["message"] = "Local job cancelled."
    return {
        "status": "cancelled",
        "job_type": job_type,
        "was_running": was_running,
        "message": "Cancelled local engine job.",
    }


def get_local_job_status(job_type: str) -> dict[str, Any]:
    """Return current status snapshot of a local job, or status='none'."""
    with _lock:
        job = _local_jobs.get(job_type)
        if not job:
            return {
                "job_type": job_type,
                "kernel_slug": "",
                "status": "none",
                "has_results": False,
                "progress_percent": 0,
                "message": f"No local {job_type} job active.",
            }
        snap = dict(job)
        if snap.get("status") == "running":
            snap["elapsed_seconds"] = round(time.time() - snap.get("started_at", time.time()), 1)
        return snap
