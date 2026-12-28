"""Tests for paper trading error handling."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from vibe_quant.paper.config import BinanceTestnetConfig, PaperTradingConfig
from vibe_quant.paper.errors import (
    ErrorCategory,
    ErrorHandler,
    RetryConfig,
    classify_error,
)
from vibe_quant.paper.node import HaltReason, NodeState, PaperTradingNode


class TestClassifyError:
    @pytest.mark.parametrize(
        ("err", "expected"),
        [
            (TimeoutError("connection timed out"), ErrorCategory.TRANSIENT),
            (ConnectionError("connection reset by peer"), ErrorCategory.TRANSIENT),
            (Exception("rate limit exceeded"), ErrorCategory.TRANSIENT),
            (OSError("socket error occurred"), ErrorCategory.TRANSIENT),
            (Exception("service temporarily unavailable"), ErrorCategory.TRANSIENT),
            (Exception("authentication failed"), ErrorCategory.FATAL),
            (Exception("Invalid API key"), ErrorCategory.FATAL),
            (Exception("insufficient balance"), ErrorCategory.FATAL),
            (Exception("position liquidation triggered"), ErrorCategory.FATAL),
            (Exception("some unknown error"), ErrorCategory.STRATEGY),
        ],
        ids=[
            "timeout",
            "connection",
            "rate-limit",
            "socket",
            "service-unavailable",
            "auth",
            "invalid-api-key",
            "insufficient-balance",
            "liquidation",
            "unknown",
        ],
    )
    def test_classify_error(self, err: Exception, expected: ErrorCategory):
        assert classify_error(err) == expected


class TestRetryConfig:
    def test_default_values(self):
        config = RetryConfig()
        assert config.max_retries == 3
        assert config.base_delay_ms == 1000
        assert config.max_delay_ms == 30000

    def test_exponential_backoff(self):
        config = RetryConfig(base_delay_ms=100, exponential_base=2.0)

        assert config.get_delay_ms(0) == 100
        assert config.get_delay_ms(1) == 200
        assert config.get_delay_ms(2) == 400
        assert config.get_delay_ms(3) == 800

    def test_delay_capped_at_max(self):
        config = RetryConfig(base_delay_ms=1000, max_delay_ms=2000)

        assert config.get_delay_ms(0) == 1000
        assert config.get_delay_ms(1) == 2000
        assert config.get_delay_ms(10) == 2000


class TestErrorHandler:
    def test_transient_increments_count(self):
        handler = ErrorHandler()
        err = TimeoutError("timeout")

        ctx1 = handler.handle_error(err, operation="connect")
        ctx2 = handler.handle_error(err, operation="connect")

        assert ctx1.retry_count == 1
        assert ctx2.retry_count == 2

    def test_transient_escalates_to_fatal(self):
        handler = ErrorHandler(
            retry_config=RetryConfig(max_retries=2),
            on_halt=MagicMock(),
        )
        err = TimeoutError("timeout")

        ctx1 = handler.handle_error(err, operation="connect")
        assert ctx1.category == ErrorCategory.TRANSIENT

        ctx2 = handler.handle_error(err, operation="connect")
        assert ctx2.category == ErrorCategory.FATAL
        assert handler._on_halt.called

    def test_fatal_error_triggers_halt(self):
        on_halt = MagicMock()
        handler = ErrorHandler(on_halt=on_halt)
        err = Exception("authentication failed")

        handler.handle_error(err, operation="auth")

        on_halt.assert_called_once()
        reason, message = on_halt.call_args[0]
        assert "fatal_error" in reason

    def test_fatal_error_triggers_alert(self):
        on_alert = MagicMock()
        handler = ErrorHandler(on_alert=on_alert)
        err = Exception("insufficient balance")

        handler.handle_error(err, operation="order")

        on_alert.assert_called_once()
        alert_type, context = on_alert.call_args[0]
        assert alert_type == "fatal_error"
        assert context.category == ErrorCategory.FATAL

    def test_strategy_error_halts_no_alert(self):
        on_halt = MagicMock()
        on_alert = MagicMock()
        handler = ErrorHandler(on_halt=on_halt, on_alert=on_alert)
        err = ValueError("invalid parameter")

        handler.handle_error(err, operation="validate")

        on_halt.assert_called_once()
        on_alert.assert_not_called()

    def test_reset_retry_count(self):
        handler = ErrorHandler()
        err = TimeoutError("timeout")

        handler.handle_error(err, operation="connect")
        handler.handle_error(err, operation="connect")

        handler.reset_retry_count(operation="connect")

        ctx = handler.handle_error(err, operation="connect")
        assert ctx.retry_count == 1


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_errors.db"


class TestNodeErrorIntegration:
    def test_fatal_error_halts_node(self, db_path: Path):
        binance = BinanceTestnetConfig("key", "secret")
        config = PaperTradingConfig(
            trader_id="PAPER-001",
            binance=binance,
            symbols=["BTCUSDT"],
            strategy_id=1,
            db_path=db_path,
        )
        node = PaperTradingNode(config)
        node._status.state = NodeState.RUNNING

        err = Exception("authentication failed")
        node.handle_error(err, operation="auth")

        assert node.status.state == NodeState.HALTED
        assert node.status.halt_reason == HaltReason.ERROR

    def test_resume_from_halt_after_error(self, db_path: Path):
        binance = BinanceTestnetConfig("key", "secret")
        config = PaperTradingConfig(
            trader_id="PAPER-001",
            binance=binance,
            symbols=["BTCUSDT"],
            strategy_id=1,
            db_path=db_path,
        )
        node = PaperTradingNode(config)
        node._kill_monitor.poll_once(node._state_manager)  # fresh clean kill-switch snapshot
        node._status.state = NodeState.RUNNING

        err = Exception("authentication failed")
        node.handle_error(err, operation="auth")
        assert node.status.state == NodeState.HALTED

        result, _ = node.resume()
        assert result is True
        assert node.status.state == NodeState.RUNNING
        assert node.status.halt_reason is None


class TestStateTransitions:
    def test_halted_resumes_to_previous_paused_state(self, db_path: Path):
        binance = BinanceTestnetConfig("key", "secret")
        config = PaperTradingConfig(
            trader_id="PAPER-001",
            binance=binance,
            symbols=["BTCUSDT"],
            strategy_id=1,
            db_path=db_path,
        )
        node = PaperTradingNode(config)
        node._kill_monitor.poll_once(node._state_manager)  # fresh clean kill-switch snapshot
        node._status.state = NodeState.PAUSED

        err = Exception("authentication failed")
        node.handle_error(err, operation="reconnect")
        assert node.status.state == NodeState.HALTED

        result, _ = node.resume()
        assert result is True
        assert node.status.state == NodeState.PAUSED
