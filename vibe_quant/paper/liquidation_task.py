"""The paper session's exchange-liquidation watch: one report-only task beside the control loop.

The venue can close a position on its own (liquidation, ADL) without NT seeing the fill. This
task polls Binance's forced orders, writes a LIQUIDATION event and alerts. It holds no
reference to the strategy, the guard or the exec engine, so it can never trade.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, cast

from vibe_quant.logging.events import EventType
from vibe_quant.paper import lineage
from vibe_quant.paper.config import ConfigurationError
from vibe_quant.paper.force_orders import build_binance_fetch
from vibe_quant.paper.journal import Alert, ns_to_dt
from vibe_quant.paper.liquidation_watch import (
    FORCE_ORDERS_WEIGHT,
    IP_WEIGHT_LIMIT_PER_MIN,
    WATCH_WEIGHT_BUDGET_PER_MIN,
    LiquidationWatcher,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from vibe_quant.paper.config import PaperTradingConfig
    from vibe_quant.paper.force_orders import ForceOrder
    from vibe_quant.paper.journal import SessionJournal
    from vibe_quant.paper.run_config import ResolvedRunConfig

#: Moved out of the node: keep its logger name, so an operator's log filter stays valid.
logger = logging.getLogger("vibe_quant.paper.node")


class LiquidationTask:
    """Runs the :class:`LiquidationWatcher` for the session and reports what it finds."""

    def __init__(
        self,
        config: PaperTradingConfig,
        journal: SessionJournal,
        resolved: Callable[[], ResolvedRunConfig | None],
        now: Callable[[], datetime],
    ) -> None:
        self._config = config
        self._journal = journal
        self._resolved = resolved
        self._now = now
        self.task: asyncio.Task[None] | None = None
        self.stop_event = asyncio.Event()
        self.watcher: LiquidationWatcher | None = None
        # R50b: the restored watch state plus the checkpoint timestamp it is anchored to.
        self.restored_watch: dict[str, dict[str, int]] | None = None
        self.restored_watch_ms = 0

    def now_ms(self) -> int:
        """Wall clock in epoch milliseconds (R50: one seam for the watch cursors)."""
        return int(self._now().timestamp() * 1_000)

    def start(self) -> None:
        """Start the report-only watch task beside the control loop (R47, R53)."""
        self.stop_event = asyncio.Event()
        self.task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """R53: set the stop event, cancel the task, never hang and never raise."""
        task = self.task
        self.task = None
        self.stop_event.set()
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    def state(self) -> dict[str, dict[str, int]] | None:
        """The watch state a checkpoint stores; None when there is nothing to keep."""
        if self.watcher is not None:
            # R50/R52b: per-symbol cursors and the keys delivered so far. This periodic
            # checkpoint is what bounds re-alerting after a crash.
            return self.watcher.state()
        if self.restored_watch is not None:
            # R50d: a checkpoint written while no watcher runs (the one `_initialize`
            # saves, an early-failure shutdown, a failed watcher) must not drop the
            # restored cursors and `seen`, or the downtime gap is never rescanned.
            return self._unstarted_watch_state()
        return None

    async def _loop(self) -> None:
        """Poll forceOrders until shutdown (R47-R53, REPORT ONLY).

        A failure here can lose an alert but never move a position, so it is logged and
        ends the task instead of stopping the node: the watcher holds no reference to the
        strategy, the guard or the exec engine (R49).
        """
        try:
            watcher = self.build_watcher()
            await watcher.run(self.stop_event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # R4 (k8oei): class only. ``logger.exception`` would print the active
            # exception's ``__context__`` chain (a fetch error with signature/apiKey text).
            logger.error(
                "liquidation watch task failed (%s); paper trading continues", type(exc).__name__
            )
            # R52g: a dead detector must not be silent. Only the exception class is
            # reported: its text can carry request URLs or credentials.
            message = f"liquidation watch failed: {type(exc).__name__}"
            with contextlib.suppress(Exception):
                # R1/irdig: the alert goes out even if the write raises; the write's
                # own error is already logged, and this terminal handler never raises.
                await self._journal.record_durable(
                    EventType.RISK_CHECK,
                    {
                        "action": "liquidation_watch_failed",
                        "message": message,
                        "passed": False,
                    },
                    Alert(
                        "error", f"{message}; exchange liquidations are NOT being reported", True
                    ),
                )

    def build_watcher(self) -> LiquidationWatcher:
        """Build the watcher from the node's own Binance config and checkpoint (R50)."""
        resolved = self._resolved()
        if resolved is None:
            raise ConfigurationError("run config not resolved before the liquidation watcher")
        binance = self._config.binance
        fetch = build_binance_fetch(
            binance.api_key, binance.api_secret, binance.account_type, binance.testnet
        )
        cursors: dict[str, int] | None = None
        seen: dict[str, int] | None = None
        restored = self.restored_watch
        if restored is not None:
            cursors = lineage.watch_cursors(restored, self.restored_watch_ms, resolved.symbols)
            seen = restored["seen"]
        watcher = LiquidationWatcher(
            fetch,
            resolved.symbols,
            on_liquidation=self.on_liquidation,
            on_warning=self.on_warning,
            on_recovered=self.on_recovered,
            now_ms=self.now_ms,
            cursors=cursors,
            seen=seen,
        )
        weight = watcher.weight_per_minute()
        if weight > WATCH_WEIGHT_BUDGET_PER_MIN:
            logger.warning(
                "paper %s: liquidation watch request weight %d/min over the %d/min budget "
                "(%d symbols x %d per 60 s; Binance IP cap %d/min)",
                self._config.trader_id,
                weight,
                WATCH_WEIGHT_BUDGET_PER_MIN,
                len(watcher.state()["cursors"]),
                FORCE_ORDERS_WEIGHT,
                IP_WEIGHT_LIMIT_PER_MIN,
            )
        self.watcher = watcher
        return watcher

    def _unstarted_watch_state(self) -> dict[str, dict[str, int]]:
        """The restored watch state as it stands before a watcher exists (R50d).

        Traded symbols the stored state omits get the checkpoint timestamp, the same
        cursor ``build_watcher`` would give them (R50c).
        """
        restored = self.restored_watch
        assert restored is not None
        resolved = self._resolved()
        symbols = resolved.symbols if resolved is not None else []
        return {
            "cursors": lineage.watch_cursors(restored, self.restored_watch_ms, symbols),
            "seen": dict(restored["seen"]),
        }

    async def on_liquidation(self, order: ForceOrder) -> None:
        """Report one exchange-initiated close: one event, one CRITICAL alert (R47).

        R47b: a missing or failing event writer RAISES, so the watcher fails that
        symbol's cycle (its cursor stays put) and delivers the row on the next one.
        R1/irdig: a failing write does not cost the alert - it is sent, with this
        same text, before the writer's own exception is re-raised (a duplicate alert
        on the retry is accepted). Nothing is swallowed here and nothing is ordered:
        paper cannot reproduce the venue's close, it can only say that it happened.
        """
        if not self._journal.has_writer:
            raise RuntimeError("cannot report an exchange liquidation without an event writer")
        margin_type = cast("ResolvedRunConfig", self._resolved()).margin_type
        # R47e: the event's own vocabulary ('isolated'/'cross'), not the venue's
        # 'ISOLATED'/'CROSSED' margin type.
        mode = "isolated" if margin_type == "ISOLATED" else "cross"
        await self._journal.record_durable(
            EventType.LIQUIDATION,
            {
                "source": "binance_force_orders",
                "position_id": f"{order.symbol}-PERP.BINANCE",
                "symbol": order.symbol,
                "side": order.side,
                "auto_close_type": order.auto_close_type,
                "liquidation_price": order.avg_price,
                "quantity": order.executed_qty,
                # R47: never a fake 0 - the venue's close carries no PnL we can trust.
                "loss": None,
                "ts_ns": int(order.ts_ns),
                "mode": mode,
                "venue_order_id": str(order.order_id),
                "client_order_id": order.client_order_id,
                "status": order.status,
            },
            Alert(
                "error",
                f"EXCHANGE {order.auto_close_type} {order.symbol} {order.side} "
                f"qty {order.executed_qty} @ {order.avg_price} (order {order.order_id}); "
                f"{self._scope(order.symbol)}; NO paper action taken",
                True,
            ),
            timestamp=ns_to_dt(order.ts_ns),
        )

    def _scope(self, symbol: str) -> str:
        """toqng: a carried symbol's alert says the position predates this session."""
        resolved = self._resolved()
        if resolved is not None and symbol not in resolved.symbols:
            return "not traded this session (position left by an earlier session)"
        return "paper position state may be stale"

    async def on_warning(self, message: str) -> None:
        """R52: a degraded detector warns critically (bounded per 60 s); a clamp does not.

        The degraded notice is sent once per episode, at the failure that opens it, so
        a limiter drop after an unrelated recent ERROR would lose it for good (wi1m0).
        """
        degraded = message.startswith("liquidation detector degraded:")
        await self._journal.record_durable(
            EventType.RISK_CHECK,
            {"action": "liquidation_watch_degraded", "message": message, "passed": False},
            Alert(
                "error",
                f"WARNING: {message}",
                critical=degraded,
                monitor="liquidation:degraded" if degraded else None,
            ),
        )

    async def on_recovered(self, symbol: str, failures: int) -> None:
        """R52: the first success after a degraded run is reported once."""
        await self._journal.record_durable(
            EventType.RISK_CHECK,
            {
                "action": "liquidation_watch_recovered",
                "symbol": symbol,
                "failures": failures,
                "passed": True,
            },
            # Critical: sent within 60 s of the degraded alert sharing this ERROR window,
            # so the limit would drop it and leave the operator on "degraded" (wi1m0).
            Alert(
                "error",
                f"liquidation detector recovered: {symbol} after {failures} failures",
                critical=True,
                monitor="liquidation:recovered",
            ),
        )


__all__ = ["LiquidationTask"]
