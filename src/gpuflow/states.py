"""Explicit job/task state machine and structured error taxonomy (SF-102, V3-GF-03)."""
from __future__ import annotations

from enum import Enum


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_RESOURCE = "waiting_resource"
    RETRY_WAIT = "retry_wait"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    FAILED = "failed"


TERMINAL_STATES = frozenset({JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED})

ALLOWED_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.QUEUED: frozenset({JobState.RUNNING, JobState.CANCELLED, JobState.FAILED}),
    JobState.RUNNING: frozenset({
        JobState.WAITING_RESOURCE,
        JobState.RETRY_WAIT,
        JobState.CANCEL_REQUESTED,
        JobState.CANCELLED,
        JobState.COMPLETED,
        JobState.FAILED,
    }),
    JobState.WAITING_RESOURCE: frozenset({JobState.QUEUED, JobState.RUNNING, JobState.CANCELLED, JobState.FAILED}),
    JobState.RETRY_WAIT: frozenset({JobState.QUEUED, JobState.RUNNING, JobState.CANCELLED, JobState.FAILED}),
    JobState.CANCEL_REQUESTED: frozenset({JobState.CANCELLED}),
    JobState.COMPLETED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
}


class ErrorCategory(str, Enum):
    RESOURCE_WAIT = "RESOURCE_WAIT"
    OOM = "OOM"
    TIMEOUT = "TIMEOUT"
    TRANSIENT_SERVICE = "TRANSIENT_SERVICE"
    PERMANENT_CONFIG = "PERMANENT_CONFIG"
    VALIDATION = "VALIDATION"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"


class TaskFailureKind(str, Enum):
    """Typed failure classification preserved across ExecutionRunner boundaries (V3-GF-03)."""

    PERMANENT = "permanent"
    RETRYABLE_RESOURCE = "retryable_resource"
    CANCELLED = "cancelled"
    ADAPTER_ERROR = "adapter_error"
    TIMEOUT = "timeout"
    CHECKPOINT_ERROR = "checkpoint_error"


class TaskFailure(RuntimeError):
    """Typed exception allowing engine adapters to surface structured failure semantics."""

    def __init__(
        self,
        message: str,
        *,
        kind: TaskFailureKind = TaskFailureKind.ADAPTER_ERROR,
        code: str = "ADAPTER_ERROR",
        retryable: bool = False,
    ):
        super().__init__(message)
        self.kind = kind
        self.code = code
        self.retryable = retryable


class ResourceUnavailableError(TaskFailure):
    """Raised when a task cannot proceed due to temporary hardware/service resource pressure."""

    def __init__(self, message: str, *, code: str = "RESOURCE_WAIT"):
        super().__init__(
            message,
            kind=TaskFailureKind.RETRYABLE_RESOURCE,
            code=code,
            retryable=True,
        )


class TaskCancelledError(TaskFailure):
    """Raised when cooperative cancellation stops an in-flight task."""

    def __init__(self, message: str = "Görev iptal edildi."):
        super().__init__(
            message,
            kind=TaskFailureKind.CANCELLED,
            code="CANCELLED",
            retryable=False,
        )


class InvalidTransitionError(ValueError):
    """Raised when attempting an illegal job state transition."""


def assert_transition(current: str | JobState, target: str | JobState) -> JobState:
    cur = JobState(current)
    nxt = JobState(target)
    if nxt not in ALLOWED_TRANSITIONS[cur]:
        raise InvalidTransitionError(f"Geçersiz durum geçişi: {cur.value} -> {nxt.value}")
    return nxt
