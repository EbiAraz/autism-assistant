"""In-memory background job registry with a single-worker thread pool."""
from __future__ import annotations

import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)


class JobManager:
    def __init__(self, max_workers: int = 1) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def submit(
        self,
        kind: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Job:
        job_id = uuid.uuid4().hex[:12]
        job = Job(id=job_id, kind=kind, status="queued", message="Queued…")
        with self._lock:
            self._jobs[job_id] = job

        def _runner() -> None:
            with job._lock:
                job.status = "running"
                job.message = "Starting…"
                job.progress = 0.0

            def progress_callback(pct: float, msg: str) -> None:
                with job._lock:
                    job.progress = float(pct)
                    job.message = msg

            try:
                # Inject progress_callback if the callable accepts it
                result = None
                try:
                    result = fn(*args, progress_callback=progress_callback, **kwargs)
                except TypeError:
                    result = fn(*args, **kwargs)
                with job._lock:
                    job.status = "done"
                    job.progress = 1.0
                    job.message = "Complete"
                    job.result = result if isinstance(result, dict) else {"value": result}
            except Exception as exc:
                with job._lock:
                    job.status = "error"
                    job.error = str(exc)
                    job.message = f"Failed: {exc}"
                    job.result = {"traceback": traceback.format_exc()}

        self._executor.submit(_runner)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def to_dict(self, job: Job) -> dict[str, Any]:
        with job._lock:
            return {
                "id": job.id,
                "kind": job.kind,
                "status": job.status,
                "progress": job.progress,
                "message": job.message,
                "result": job.result,
                "error": job.error,
            }


job_manager = JobManager(max_workers=1)
