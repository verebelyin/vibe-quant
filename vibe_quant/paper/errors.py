"""Error handling for paper trading.

Provides error classification, handling, and retry logic for transient errors.
Supports halt-and-alert for fatal errors and strategy state management.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


class ErrorCategory(StrEnum):
    """Categories of errors for handling decisions."""

    TRANSIENT = "transient"  # Retry-able (network, timeout, rate limit)
    FATAL = "fatal"  # Halt strategy, alert, require manual intervention
    STRATEGY = "strategy"  # Strategy-specific error, halt strategy only


_TRANSIENT_PATTERNS = frozenset(
    {
        "timeout",
        "connection reset",
        "connection refused",
        "connection closed",
        "rate limit",
        "too many requests",
        "service unavailable",
        "gateway timeout",
        "temporarily unavailable",
        "network unreachable",
        "dns resolution",
        "socket error",
        "ssl error",
        "eof occurred",
        "broken pipe",
        "reconnect",
        "retry",
    }
)

_FATAL_PATTERNS = frozenset(
    {
        "authentication failed",
        "invalid api key",
        "invalid signature",
        "account suspended",
        "insufficient balance",
        "margin insufficient",
        "liquidation",
        "position not found",
        "order rejected",
        "invalid order",
        "permission denied",
        "access denied",
        "forbidden",
    }
)


def classify_error(exception: BaseException) -> ErrorCategory:
    error_msg = str(exception).lower()
    exc_type = type(exception).__name__.lower()

    # Check fatal patterns FIRST so e.g. "authentication failed" isn't
    # caught by the "connection" transient pattern.
    for pattern in _FATAL_PATTERNS:
        if pattern in error_msg:
            return ErrorCategory.FATAL

    for pattern in _TRANSIENT_PATTERNS:
        if pattern in error_msg or pattern in exc_type:
            return ErrorCategory.TRANSIENT

    transient_types = (
        "connection",
        "socket",
        "network",
        "ssl",
        "http",
    )
    if any(t in exc_type for t in transient_types):
        return ErrorCategory.TRANSIENT

    # Default to strategy error (safe default - halts strategy but doesn't alert)
    return ErrorCategory.STRATEGY


@dataclass
class ErrorContext:
    error: BaseException
    category: ErrorCategory
    operation: str = ""
    symbol: str = ""
    retry_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetryConfig:
    """Configuration for retry behavior.

    Attributes:
        max_retries: Maximum retry attempts.
        base_delay_ms: Base delay between retries in milliseconds.
        max_delay_ms: Maximum delay cap in milliseconds.
        exponential_base: Base for exponential backoff.
    """

    max_retries: int = 3
    base_delay_ms: int = 1000
    max_delay_ms: int = 30000
    exponential_base: float = 2.0
    # Transient errors only escalate when they repeat within this window; an
    # error after a quiet period starts a fresh count (a reconnect a day
    # must never add up to a halt).
    reset_after_secs: float = 600.0

    def get_delay_ms(self, attempt: int) -> int:
        """Backoff in milliseconds; ``attempt`` is 0-indexed."""
        delay = self.base_delay_ms * (self.exponential_base**attempt)
        return min(int(delay), self.max_delay_ms)


class ErrorHandler:
    def __init__(
        self,
        retry_config: RetryConfig | None = None,
        on_halt: Callable[[str, str], None] | None = None,
        on_alert: Callable[[str, ErrorContext], None] | None = None,
    ) -> None:
        """Initialize error handler.

        Args:
            retry_config: Retry configuration (uses defaults if None).
            on_halt: Callback(reason, message) when halt is needed.
            on_alert: Callback(alert_type, context) when alert is needed.
        """
        self._retry_config = retry_config or RetryConfig()
        self._on_halt = on_halt
        self._on_alert = on_alert
        self._transient_counts: dict[str, int] = {}
        self._transient_last: dict[str, float] = {}

    def handle_error(
        self,
        error: BaseException,
        operation: str = "",
        symbol: str = "",
    ) -> ErrorContext:
        category = classify_error(error)
        context = ErrorContext(
            error=error,
            category=category,
            operation=operation,
            symbol=symbol,
        )

        if category == ErrorCategory.TRANSIENT:
            self._handle_transient(context)
        elif category == ErrorCategory.FATAL:
            self._handle_fatal(context)
        else:  # STRATEGY
            self._handle_strategy(context)

        return context

    def _handle_transient(self, context: ErrorContext) -> None:
        key = f"{context.operation}:{context.symbol}"
        now = time.monotonic()
        last = self._transient_last.get(key)
        if last is not None and now - last > self._retry_config.reset_after_secs:
            self._transient_counts.pop(key, None)
        self._transient_last[key] = now
        current_count = self._transient_counts.get(key, 0) + 1
        self._transient_counts[key] = current_count
        context.retry_count = current_count

        # Operators hear about the first occurrence (e.g. a venue disconnect);
        # repeats in the same burst stay in the logs until escalation.
        if current_count == 1 and self._on_alert is not None:
            self._on_alert("transient_error", context)

        delay_ms = self._retry_config.get_delay_ms(current_count - 1)

        logger.warning(
            "Transient error (attempt %d/%d): %s [%s] - retry in %dms",
            current_count,
            self._retry_config.max_retries,
            context.operation,
            context.error,
            delay_ms,
            extra={
                "error_category": context.category.value,
                "operation": context.operation,
                "symbol": context.symbol,
                "retry_count": current_count,
                "delay_ms": delay_ms,
            },
        )

        if current_count >= self._retry_config.max_retries:
            logger.error(
                "Max retries exceeded for %s - escalating to fatal",
                context.operation,
            )
            context.category = ErrorCategory.FATAL
            self._handle_fatal(context)

    def _handle_fatal(self, context: ErrorContext) -> None:
        logger.critical(
            "Fatal error - halting strategy: %s [%s]",
            context.operation,
            context.error,
            extra={
                "error_category": context.category.value,
                "operation": context.operation,
                "symbol": context.symbol,
                "metadata": context.metadata,
            },
        )

        if self._on_halt is not None:
            reason = f"fatal_error:{type(context.error).__name__}"
            message = f"{context.operation}: {context.error}"
            self._on_halt(reason, message)

        if self._on_alert is not None:
            self._on_alert("fatal_error", context)

    def _handle_strategy(self, context: ErrorContext) -> None:
        """Handle strategy error with halt only (no alert)."""
        logger.warning(
            "Strategy error - halting: %s [%s]",
            context.operation,
            context.error,
            extra={
                "error_category": context.category.value,
                "operation": context.operation,
                "symbol": context.symbol,
            },
        )

        if self._on_halt is not None:
            reason = f"strategy_error:{type(context.error).__name__}"
            message = f"{context.operation}: {context.error}"
            self._on_halt(reason, message)

    def reset_retry_count(self, operation: str = "", symbol: str = "") -> None:
        """Call after a successful operation: clears its transient error state."""
        key = f"{operation}:{symbol}"
        self._transient_counts.pop(key, None)
        self._transient_last.pop(key, None)


__all__ = [
    "ErrorCategory",
    "ErrorContext",
    "ErrorHandler",
    "RetryConfig",
    "classify_error",
]
