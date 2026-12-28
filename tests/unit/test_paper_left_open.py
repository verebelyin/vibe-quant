"""No position of the bot stays without a stop unnoticed: a refused first stop, and a shutdown.

A real NautilusTrader node with the real guard, wire gate and node code, over an offline
transport that records every write.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Quantity

from tests.unit import test_paper_exit_hold as hold
from tests.unit import test_paper_wire_gate as wire
from tests.unit.test_audit_paper_node import seeded as seeded  # noqa: F401  # fixture
from tests.unit.test_paper_wire_gate import _real_send_to_fake_transport  # noqa: F401
from vibe_quant.paper.guard import GuardState, HaltReason


async def _flat(live: Any) -> None:
    wire._accept_cancels(live)


def _entry(live: Any, qty: str) -> Any:
    """An entry the guard admitted and Binance accepted; its fill is the test's."""
    order = live.strategy.order_factory.market(live.iid, OrderSide.BUY, Quantity.from_str(qty))
    live.guard._listener.on_order_admitted(order)
    live.accepted(order)
    return order


async def test_a_refused_first_stop_halts_and_closes_the_position(
    seeded: dict[str, object],  # noqa: F811
) -> None:
    """Binance refuses the first stop of a new position and takes its target. The strategy does
    not send that stop again: the refusal halts the bot, which closes the position."""
    from vibe_quant.paper.node import _GuardBridge

    async with wire._restarted(seeded, _flat, strategy=wire._compiled()) as (paper, live):
        assert wire._agree(paper)
        await wire._settle(live, paper)
        live.verified = True
        live.guard._listener = _GuardBridge(paper)
        wire._healthy_venue(live)
        refused = hold._reject_algo_posts(live)
        hold._fill_part(live, _entry(live, "1.000"), "1.000", "open", opens=True)
        for _ in range(4):
            await wire._settle(live, paper)
            live.guard._on_tick(None)
        assert len(refused) == 1
        assert live.guard.guard_state == GuardState.HALTED
        assert live.guard.halt_reason == HaltReason.ERROR
        assert hold._open_quantities(live) == []


@pytest.mark.parametrize(
    ("case", "named"),
    [
        ("entry still open", "BTCUSDT BUY 0.400"),
        ("entry filled late", "NO STOP on Binance for BTCUSDT long 0.400"),
        ("protected position stays", None),
        ("flat", None),
    ],
)
async def test_shutdown_alerts_what_binance_may_leave_unprotected(
    seeded: dict[str, object],  # noqa: F811
    case: str,
    named: str | None,
) -> None:
    """The venue holds, so the stop can neither cancel the entry nor close: after NT stopped, one
    critical alert names the entry that may still fill or the position without a stop. Nothing
    is said about a flat coin or a position whose stop rests."""
    before = hold._protected_long if case == "protected position stays" else _flat
    async with wire._restarted(seeded, before, strategy=wire._compiled()) as (paper, live):
        await wire._settle(live, paper)
        entry = _entry(live, "0.400") if case.startswith("entry") else None
        paper._latch(wire.H, kind="test")

        async def stop_async() -> None:
            live.strategy.stop()
            await live.drain()
            if case == "entry filled late":
                hold._fill_part(live, entry, "0.400", "late", opens=True)
                await live.drain()

        paper._trading_node = SimpleNamespace(cache=live.kernel.cache, stop_async=stop_async)  # type: ignore[assignment]
        sent: list[Any] = []
        paper._journal.alert = sent.append  # type: ignore[method-assign]
        real = paper._journal.record
        paper._journal.record = lambda *a, **kw: (  # type: ignore[method-assign]
            sent.append(kw["alert"]) if kw.get("alert") else real(*a, **kw)
        )
        await paper._shutdown()

        stopped = [a for a in sent if " stopped: " in a.message]
        if named is None:
            assert stopped == []
        else:
            [alert] = stopped
            assert alert.critical
            assert named in alert.message
