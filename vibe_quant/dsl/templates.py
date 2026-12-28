"""Static code templates for the DSL-to-NautilusTrader compiler.

Contains generated method bodies that are the same for every compiled strategy.
Dynamic/indicator-dependent generation stays in :mod:`compiler`.

The generated runtime is shared by screening/discovery, validation AND
paper/live trading, so the order-management rules here are money-path code
(vibe-quant-e70tl.4):

* sizing never falls back to a fixed quantity -- unsizeable entries are skipped
  and logged; equity is read in the instrument's settlement currency;
  quantities are rounded DOWN to the size increment;
* no new entry while an entry order is open/in flight or a position is open;
* every exit / SL / TP order is ``reduce_only`` (an exit racing a stop fill can
  never open a reverse position);
* SL/TP are re-sized to the full position on ``PositionChanged`` (partial fills);
* ``on_start`` adopts an already-open position and re-arms missing SL/TP
  (restart recovery);
* a trailing stop never loosens, including the first update after entry.

Every venue command goes through ``_send_command`` (vibe-quant-yul7u.9): with
``command_release`` set (backtests only) it is queued in a per-instrument
outbox and sent on this strategy's OWN next datum -- NT's venue-wide latency
release let another symbol's data event release it at a stale book.

Post-only maker entries (``entry_order="post_only"``, validation only): the
entry is sized at signal time and queued as an INTENT; ``_flush_outbox`` hands
the releasing datum's price to ``_place_entry_intent``, which prices the
post-only limit ``maker_offset_ticks`` inside it (NT processes that datum
before the strategy sees it, so the limit is not marketable). Unfilled entries
are cancelled after ``maker_entry_timeout_bars`` primary bars; exit and
opposite-direction signals withdraw resting or queued entries.
"""

from __future__ import annotations

import textwrap


def _lines(src: str) -> tuple[str, ...]:
    """Dedent a template block into the tuple-of-lines form the compiler emits."""
    return tuple(textwrap.dedent(src).strip("\n").splitlines())


# ---------------------------------------------------------------------------
# Event handling (static – no DSL-dependent logic)
# ---------------------------------------------------------------------------

ON_EVENT_LINES: tuple[str, ...] = _lines(
    '''
    def on_event(self, event) -> None:
        """Handle strategy events for position tracking and SL/TP management."""
        if isinstance(event, PositionOpened):
            if event.instrument_id == self.instrument_id:
                self._sync_position_state()
                # Submit SL/TP using actual fill price from opened position
                pos = self.cache.position(event.position_id)
                if pos is not None:
                    entry_price = float(pos.avg_px_open)
                    entry_side = OrderSide.BUY if pos.side == PositionSide.LONG else OrderSide.SELL
                    self._submit_sl_tp_orders(entry_price, entry_side, pos.quantity)
        elif isinstance(event, PositionChanged):
            if event.instrument_id == self.instrument_id:
                self._sync_position_state()
                # Partial fills: keep SL/TP sized to the whole open position
                pos = self.cache.position(event.position_id)
                if pos is not None and pos.is_open:
                    self._sync_protective_orders(pos)
        elif isinstance(event, PositionClosed):
            if event.instrument_id == self.instrument_id:
                self._position_open = False
                self._position_side = None
                self._trailing_best_sl = None
                if getattr(getattr(self, 'config', None), 'protection_post_first', False):
                    self._forget_position_legs()
                # Backtests: finalize this close's modeled costs BEFORE the same-instant bar
                # sizes. The position is read from the cache, never the event (an event's
                # entry side reads SHORT: board 18e488bfbacdd638-8222).
                ledger = getattr(self, '_cost_ledger', None)
                if ledger is not None:
                    ledger.on_position_closed(self.cache.position(event.position_id))
                self._send_command(self.cancel_all_orders, self.instrument_id)
        elif isinstance(event, OrderFilled):
            if event.instrument_id == self.instrument_id:
                self._sync_position_state()
        elif isinstance(event, (OrderAccepted, OrderRejected, OrderDenied, OrderCanceled, OrderExpired, OrderCancelRejected)) and getattr(getattr(self, 'config', None), 'protection_post_first', False):
            self._on_leg_answer(event)
    '''
)

ON_STOP_LINES: tuple[str, ...] = _lines(
    '''
    def on_stop(self) -> None:
        """Strategy shutdown: close positions, then cancel orders.

        Outbox mode sends nothing: end-of-run commands stay unsent, like latency
        never releasing end-of-run closes; open positions are marked at the last
        price by the metrics layer.

        5wa7l (P13): the close goes FIRST and the cancel-all second, so a venue hold between
        the two writes leaves the resting SL/TP in place under an open position. In paper the
        cancel-all then keeps reduce-only legs while the position is open, so the legs of a
        still-open position survive this call too: they stay on the venue until the next start
        cancels them (user Q1=A), and this shutdown names them. Backtests keep NT's cancel-all,
        which still retires both legs (their end state is unchanged; ruling R-5wa7l-3).
        """
        ledger = getattr(self, '_cost_ledger', None)
        if ledger is not None:
            ledger.stopped(self.clock.timestamp_ns())
        skips = getattr(self, '_sizing_skips', None)
        if skips:
            detail = ", ".join(f"{r}={n}" for r, n in sorted(skips.items()))
            self.log.warning(f"Sizing: {sum(skips.values())} entries skipped ({detail})")
        if getattr(self.config, 'command_release', ''):
            return
        self.close_all_positions(self.instrument_id)
        self.cancel_all_orders(self.instrument_id)
        if getattr(self.config, 'protection_post_first', False):
            self._warn_left_protection()

    def _warn_left_protection(self) -> None:
        """5wa7l (user Q1=A): shutdown may leave reduce-only SL/TP on the venue (reduce-only: they
        cannot open a position) and the next start cancels them. Name every leg that may still
        rest -- a cancel still pending (a hold can refuse it) included and marked, open position
        or flat: an operator trading that symbol by hand meanwhile must know. A failure here is
        logged by class only: raised, it would stop NT before it disconnects."""
        try:
            legs = self._protective_orders(include_pending=True)
            named = ", ".join(
                f"{o.client_order_id} ({o.order_type.name} {o.quantity}"
                f"{', cancel unresolved' if o.is_pending_cancel else ''})"
                for o in legs
            )
        except Exception as exc:
            self.log.error(
                f"Shutdown: {self.instrument_id}: could not list the protection left on Binance "
                f"({type(exc).__name__}); check its open orders by hand"
            )
            return
        if not legs:
            return
        state = "position still open" if getattr(self, '_position_open', False) else "flat"
        self.log.warning(
            f"Shutdown: {self.instrument_id} {state}; reduce-only protection may still rest on "
            f"Binance: {named} -- the next start cancels them"
        )
    '''
)

ON_RESET_LINES: tuple[str, ...] = _lines(
    '''
    def on_reset(self) -> None:
        """Reset strategy state between backtest runs."""
        self._position_open = False
        self._position_side = None
        self._pending_validation_action = None
        self._trailing_best_sl = None
        self._rearm_protection = False
        self._outbox = []
        self._release_px = None
        self._maker_bars = 0
        self._sizing_skips = {}
        self._replacing = {}
        self._swap_next = {}
        self._swap_retry = set()
        self._leftover = {}
    '''
)

# Built after the strategy's own indicators by ``_build_indicators`` (vibe-quant-9sost).
BUILD_SIZING_ATR_LINES: tuple[str, ...] = _lines(
    """
    # Sizing ATR: built only when sizing_mode="atr" (a risk run reads nothing new)
    self._sizing_atr = None
    if getattr(self.config, 'sizing_mode', 'risk') == 'atr':
        from vibe_quant.dsl.nt_indicators import WilderAverageTrueRange as _SizingATR
        self._sizing_atr = _SizingATR(self.config.sizing_atr_period)
    """
)

# on_start registers the sizing ATR LAST, after the strategy's own indicators (cold mode only).
ON_START_REGISTER_SIZING_ATR_LINES: tuple[str, ...] = _lines(
    """
    if self._sizing_atr is not None:
        self.register_indicator_for_bars(self.primary_bar_type, self._sizing_atr)
    """
)

# Appended to the generated on_start (after indicator registration).
ON_START_RECOVERY_LINES: tuple[str, ...] = _lines(
    """
    # Restart recovery: adopt an already-open position (reconciled into the
    # cache) and make sure it carries SL/TP; ATR-based levels wait for warmup.
    self._sync_position_state()
    if self._position_open and not self._ensure_protection():
        self._rearm_protection = True
    """
)

# Inserted in the generated on_start right after the bar subscriptions.
ON_START_OUTBOX_LINES: tuple[str, ...] = _lines(
    """
    # Command outbox: queued commands are released by this instrument's OWN
    # next trade tick / detail bar, never by another symbol's data event.
    _release = getattr(self.config, 'command_release', '')
    if _release and getattr(self.config, 'execution_delay_probability', 0.0) > 0:
        # The outbox IS the execution delay; a one-bar defer on top double-delays.
        raise ValueError("command_release needs execution_delay_probability=0")
    if _release == "trade_tick":
        self.subscribe_trade_ticks(self.instrument_id)
    elif _release == "bar":
        _bar_type = getattr(self.config, 'command_release_bar_type', '')
        if not _bar_type:
            raise ValueError("command_release='bar' needs command_release_bar_type")
        self._command_release_bar_type = BarType.from_str(_bar_type)
        if self._command_release_bar_type.instrument_id != self.instrument_id:
            raise ValueError(
                f"command_release_bar_type {self._command_release_bar_type} is not "
                f"for {self.instrument_id}"
            )
        self.subscribe_bars(self._command_release_bar_type)
    elif _release:
        raise ValueError(f"Unknown command_release {_release!r}")
    if self.config.entry_order not in ("market", "post_only"):
        raise ValueError(f"Unknown entry_order {self.config.entry_order!r}")
    if self._post_only and self.config.maker_offset_ticks < 1:
        # offset 0 sits AT the book: NT rejects every post-only order that would take
        raise ValueError("maker_offset_ticks must be >= 1")
    if self._post_only and self.config.maker_entry_timeout_bars < 1:
        raise ValueError("maker_entry_timeout_bars must be >= 1")
    """
)

ON_TRADE_TICK_LINES: tuple[str, ...] = _lines(
    '''
    def on_trade_tick(self, tick: TradeTick) -> None:
        """Command outbox: this instrument's own trade tick releases queued commands."""
        if tick.instrument_id == self.instrument_id:
            self._flush_outbox(tick.ts_init, float(tick.price))
    '''
)

# ---------------------------------------------------------------------------
# Paper warm seam (static; OFF while ``_warm_wm`` is None = today's behaviour)
# ---------------------------------------------------------------------------

# ``__init__`` state, indented into the generated ``__init__``.
WARM_INIT_LINES: tuple[str, ...] = _lines(
    """
    # Paper warm seam: {bar type: last fed ts_event}; None = off (backtests, cold paper)
    self._warm_wm: dict | None = None
    self._warm_inds: dict = {}
    self._warm_queue: list = []
    self._warm_pending: set = set()
    self._warm_gaps: dict = {}
    self._warm_edge: dict = {}
    self._warm_settled: set = set()
    self._warm_recent: dict = {}
    self._warm_step: dict = {}
    self._warm_rank: dict = {}
    self._warm_pta_tf: dict = {}
    self._warm_dropped = 0
    self._warm_close_mismatches = 0
    self._warm_late_gap_bars = 0
    # Node seam: fn(bar_type, wm, ts) schedules an off-loop REST fetch of the bars in (wm, ts)
    self._warm_request_topup = None
    """
)

WARM_METHODS_LINES: tuple[str, ...] = _lines(
    '''
    def _warm_from(self, seed: dict) -> None:
        """Install a REST seed ({str(bar_type): closed bars, oldest first}) BEFORE the node starts.

        Builds the indicators, installs the compute_fn columns through the validation
        precompute seam, then replays every seed bar in (ts_event, timeframe rank) order
        through the same non-signal sequence a live bar takes, so ``_prev_values`` is taken
        at each primary bar. Afterwards NO indicator is registered with NT: ``_warm_ingress``
        feeds them by hand. Needs no instrument in the cache; ``on_start`` skips the build.
        """
        self._init_bar_types()
        self._build_indicators()
        needed = {self.primary_bar_type, *self._warm_inds, *self._warm_pta_tf}
        for bt in needed:
            if str(bt) not in seed or not seed[str(bt)]:
                kind = "primary " if bt == self.primary_bar_type else ""
                raise ValueError(f"warm seed has no bars for the {kind}bar type {bt}")
        by_type = {bt: seed[str(bt)] for bt in needed}
        self._warm_pta_install(by_type)
        items = [(int(b.ts_event), self._warm_rank[bt], b) for bt, bars in by_type.items() for b in bars]
        items.sort(key=lambda item: (item[0], item[1]))
        for _ts, _rank, bar in items:
            self._warm_replay_bar(bar)
        self._warm_pta_release()  # live bars recompute
        self._warm_wm = {bt: int(bars[-1].ts_event) for bt, bars in by_type.items()}
        self._warm_edge = dict(self._warm_wm)
        self._warm_recent = {
            bt: {int(b.ts_event): float(b.close) for b in bars[-8:]} for bt, bars in by_type.items()
        }

    def _warm_replay_bar(self, bar: Bar) -> None:
        """One bar through the non-signal sequence: NT indicators, compute_fn buffer, then (primary
        bar) last close and prev values: the per-bar work of ``on_bar`` minus signal evaluation."""
        bt = bar.bar_type
        for ind in self._warm_inds.get(bt, ()):
            ind.handle_bar(bar)
        tf = self._warm_pta_tf.get(bt)
        if tf is not None:
            self._feed_pta_buffer(tf, bar)
        if bt == self.primary_bar_type:
            self._last_close = float(bar.close)
            if self._indicators_ready():
                self._update_prev_values(bar)

    def _warm_ingress(self, bar: Bar) -> bool:
        """First statement of ``on_bar`` in warm mode: True = the bar goes on through ``on_bar``.

        Keyed by ``bar.ts_event`` (live ``ts_init`` is the receive time) against the bar type's
        watermark: a REST duplicate (ts <= wm) is dropped; the next bar (ts == wm + step) feeds the
        bar type's NT indicators (NT would have done it before ``on_bar``) and advances wm; a later
        bar (a gap at handover) is queued and the node is asked for the missing bars. While ANY
        bar type is pending every bar is queued: no signals, entries or signal exits; the venue
        SL/TP keep working.
        """
        bt = bar.bar_type
        wm = self._warm_wm.get(bt)
        if wm is None:
            return True  # no indicator on this bar type
        ts = int(bar.ts_event)
        if ts <= wm:
            self._warm_dropped += 1
            known = self._warm_recent.get(bt, {}).get(ts)
            if known is not None and known != float(bar.close):
                self._warm_close_mismatches += 1
                self.log.warning(
                    f"warm: websocket bar {bt} {ts} closes {float(bar.close)}, the REST seed {known}"
                )
            return False
        step = self._warm_step[bt]
        if not self._warm_pending and (ts == wm + step or (ts > wm + step and bt in self._warm_settled)):
            if ts > wm + step:
                self._warm_late_gap_bars += (ts - wm) // step - 1
                self.log.warning(
                    f"warm: {(ts - wm) // step - 1} bar(s) missing before {bt} {ts} "
                    f"({self._warm_late_gap_bars} in total); fed as is"
                )
            for ind in self._warm_inds.get(bt, ()):
                ind.handle_bar(bar)
            self._warm_wm[bt] = ts
            self._warm_edge[bt] = ts
            self._warm_settled.add(bt)
            return True
        self._warm_queue.append(bar)
        edge = self._warm_edge[bt]
        if ts > edge + step and bt not in self._warm_pending:
            self._warm_pending.add(bt)
            if self._warm_request_topup is None:
                self.log.error(f"warm: {bt} needs a top-up after {edge} and no node seam is set")
            else:
                self._warm_request_topup(bt, edge, ts)
        self._warm_edge[bt] = max(edge, ts)
        return False

    def _warm_hole_requested(self, bt: BarType) -> bool:
        """True when bars between the watermark and the newest queued bar of ``bt`` are still
        missing (a hole that opened while it was pending): the first one is requested and ``bt``
        stays pending, so nothing replays and no signal runs until every bar is present."""
        step = self._warm_step[bt]
        present = {int(b.ts_event) for b in self._warm_gaps.get(bt, ())}
        present.update(int(b.ts_event) for b in self._warm_queue if b.bar_type == bt)
        ts = self._warm_wm[bt] + step
        while ts <= self._warm_edge[bt]:
            if ts not in present:
                nxt = min(t for t in present if t > ts)
                self._warm_pending.add(bt)
                if self._warm_request_topup is None:
                    self.log.error(f"warm: {bt} still misses bars from {ts} and no node seam is set")
                else:
                    self._warm_request_topup(bt, ts - step, nxt)
                return True
            ts += step
        return False

    def _warm_feed_topup(self, bar_type: BarType, bars: list) -> None:
        """The node's off-loop fetch of the bars missing before the queued ones has landed.

        Once no bar type is pending, the gap bars and the queued bars of every bar type are fed in
        (ts_event, timeframe rank) order through the non-signal sequence (a bar the watermark
        already covers is skipped, so a duplicate is fed once and the REST copy wins), then a
        position adopted without protection gets it NOW, not at the next primary bar.
        """
        if bar_type not in self._warm_pending:
            self.log.warning(f"warm: top-up for {bar_type} that is not pending, ignored")
            return
        self._warm_pending.discard(bar_type)
        # fetched bars are never discarded: a bar type may complete several top-ups before the flush
        self._warm_gaps.setdefault(bar_type, []).extend(bars)
        if self._warm_hole_requested(bar_type):
            return
        if self._warm_pending:
            return
        items = [b for gap in self._warm_gaps.values() for b in gap]
        items.extend(self._warm_queue)
        items.sort(key=lambda b: (int(b.ts_event), self._warm_rank[b.bar_type]))
        for b in items:
            bt = b.bar_type
            ts = int(b.ts_event)
            wm = self._warm_wm[bt]
            if ts <= wm:
                continue
            if ts > wm + self._warm_step[bt]:
                self._warm_late_gap_bars += (ts - wm) // self._warm_step[bt] - 1
                self.log.warning(f"warm: bars still missing before {bt} {ts} after the top-up; fed as is")
            self._warm_replay_bar(b)
            self._warm_wm[bt] = ts
            self._warm_edge[bt] = ts
            self._warm_settled.add(bt)
        self._warm_gaps.clear()
        self._warm_queue = []
        if self._rearm_protection:
            self._ensure_protection()
    '''
)

# Installs the replayed compute_fn columns of the seed (non-context compute_fn strategies only).
WARM_PTA_SEAM_LINES: tuple[str, ...] = _lines(
    '''
    def _warm_pta_install(self, by_type: dict) -> None:
        """Install the seed's replayed compute_fn columns through the validation precompute seam."""
        import pandas as pd

        from vibe_quant.dsl.pta_replay import PtaPrecomputed, strategy_pta_columns

        meta = type(self)._PTA_META
        pre: dict = {}
        for tf in sorted({tf for _, tf in meta.values()}):
            bars = by_type[getattr(self, f"bar_type_{tf}")]
            try:
                frame = pd.DataFrame(
                    {
                        "open": [float(b.open) for b in bars],
                        "high": [float(b.high) for b in bars],
                        "low": [float(b.low) for b in bars],
                        "close": [float(b.close) for b in bars],
                        "volume": [float(b.volume) for b in bars],
                    }
                )
                columns = strategy_pta_columns(
                    self._pta_params, meta, self._pta_buffer_cap, tf, frame
                )
                pre[tf] = PtaPrecomputed(
                    [int(b.ts_init) for b in bars],
                    [float(b.close) for b in bars],
                    [(key, column.tolist()) for key, column in columns],
                )
            except Exception as exc:  # the live per-bar path is the exact reference
                self.log.warning(f"warm seed {tf}: precompute off ({type(exc).__name__}: {exc})")
        if pre:
            self._pta_pre = pre

    def _warm_pta_release(self) -> None:
        """The seed is replayed: live bars recompute."""
        self._pta_pre = None
    '''
)

# Strategies without the seam (no compute_fn indicator, or a needs_context one): nothing to install.
WARM_PTA_NOOP_LINES: tuple[str, ...] = _lines(
    '''
    def _warm_pta_install(self, by_type: dict) -> None:
        """No precompute seam: compute_fn indicators (if any) recompute per seed bar."""

    def _warm_pta_release(self) -> None:
        """No precompute seam."""
    '''
)

# ---------------------------------------------------------------------------
# compute_fn (pandas) indicator buffers (static; emitted only when needed)
# ---------------------------------------------------------------------------

PTA_FEED_LINES: tuple[str, ...] = (
    "def _feed_pta_buffer(self, tf: str, bar: Bar) -> None:",
    '    """Append a bar to its timeframe buffer, trim, recompute that timeframe.',
    "",
    "    PtaBuffer trims to the cap (with 25% slack so the trim amortizes):",
    "    recomputing indicators over full history every bar is O(n^2) across a",
    "    backtest and dominates 1m-data runtime.",
    "",
    "    The buffer is always filled. A runner may install precomputed columns in",
    "    ``_pta_pre`` ({tf: PtaPrecomputed}); a bar they cover (same ts_init and close)",
    "    writes the identical values and skips the recompute, any other bar recomputes.",
    '    """',
    "    self._pta_bufs[tf].append(",
    "        float(bar.open), float(bar.high), float(bar.low), float(bar.close), float(bar.volume)",
    "    )",
    "    _pre = self._pta_pre.get(tf) if self._pta_pre is not None else None",
    "    if _pre is not None and _pre.feed(self._pta_values, bar.ts_init, float(bar.close)):",
    "        return",
    "    self._update_pta_indicators(tf)",
)

# ---------------------------------------------------------------------------
# Order submission and position management (static)
# ---------------------------------------------------------------------------

ORDER_METHODS_LINES: tuple[str, ...] = _lines(
    '''
    def _has_pending_entry(self) -> bool:
        """True while an entry (non-reduce-only) order of this strategy is open, in
        flight or queued in the command outbox."""
        for order in self.cache.orders_open(instrument_id=self.instrument_id, strategy_id=self.id):
            if not order.is_reduce_only:
                return True
        for order in self.cache.orders_inflight(instrument_id=self.instrument_id, strategy_id=self.id):
            if not order.is_reduce_only:
                return True
        for _ts, fn, args in self._outbox:
            if fn == self.submit_order and not args[0].is_reduce_only:
                return True
            if fn == self._place_entry_intent:
                return True
        return False

    def _send_command(self, fn, *args) -> None:
        """Send a venue command (submit/cancel) now, or queue it in the outbox.

        command_release "" (live, paper, 1m strategies) sends immediately.
        Otherwise (queue ts, fn, args) waits for _flush_outbox on this
        instrument's own next datum.
        """
        if getattr(self.config, 'command_release', ''):
            self._outbox.append((self.clock.timestamp_ns(), fn, args))
            return
        if self._entry_command_ok(fn, args):
            fn(*args)

    def _flush_outbox(self, ts: int, price: float) -> None:
        """Send queued commands with queue ts < ts, in order (strict: a datum at
        the queue ts itself never releases). ``price`` is the releasing datum's
        price: queued entry intents are priced from it."""
        if not self._outbox:
            return
        ready = [cmd for cmd in self._outbox if cmd[0] < ts]
        if not ready:
            return
        self._outbox = [cmd for cmd in self._outbox if cmd[0] >= ts]
        self._release_px = price
        for _ts, fn, args in ready:
            if self._entry_command_ok(fn, args, price):
                fn(*args)
        self._release_px = None

    def _entry_command_ok(self, fn, args, price: float | None = None) -> bool:
        """Margin gate of a market ENTRY at its venue-call instant (False = refused, the
        command is dropped). ``price`` is the releasing datum's; immediate sends use the current
        bar close. Post-only intents gate themselves in _place_entry_intent."""
        if getattr(fn, '__name__', '') == 'submit_order' and not args[0].is_reduce_only:
            px = self._last_close if price is None else price
            return self._entry_margin_ok(args[0].quantity, px, args[0].client_order_id)
        return True

    def _entry_margin_ok(self, qty, price: float, exclude_id=None) -> bool:
        """Backtest margin limit (the one rule of vibe_quant.margin_limit): open positions +
        pending entries + this entry must fit ``max_margin_pct`` of NT equity. Every item
        uses the run leverage (``margin_leverage``). Off (None): True, reads nothing."""
        limit = getattr(self.config, 'max_margin_pct', None)
        if limit is None:
            return True
        venue = self.instrument_id.venue
        ccy = self.instrument.get_settlement_currency()
        money = self.portfolio.equity(venue).get(ccy)
        equity = None if money is None else money.as_decimal()
        ledger = getattr(self, '_cost_ledger', None)
        if equity is not None and ledger is not None:
            # costed equity: modeled costs NT never booked, paid through this instant
            paid = ledger.paid_through(
                self.clock.timestamp_ns(), self.cache.positions_open(venue=venue)
            )
            equity -= Decimal(str(paid))
        leverage = self.config.margin_leverage

        def item(iid, quantity, px) -> MarginItem:
            multiplier = self.cache.instrument(iid).multiplier.as_decimal()
            return MarginItem(
                abs(quantity.as_decimal()) * Decimal(str(px)) * multiplier, leverage, str(iid)
            )

        open_items = [
            item(pos.instrument_id, pos.quantity, pos.avg_px_open)
            for pos in self.cache.positions_open(venue=venue)
        ]
        pending_items = []
        unpriced = None
        for order in unique_pending_entries(
            self.cache.orders_open(venue=venue),
            self.cache.orders_inflight(venue=venue),
            exclude_client_order_id=exclude_id,
        ):
            px = getattr(order, 'price', None)
            if px is None:
                px = self.cache.price(order.instrument_id, PriceType.LAST)
            if px is None:
                unpriced = order.instrument_id
                break
            pending_items.append(item(order.instrument_id, order.leaves_qty, px))
        if unpriced is not None:
            reason = f"no reference price for pending {unpriced}"
        else:
            decision = check_entry_margin(
                open_items=open_items,
                pending_items=pending_items,
                new_item=item(self.instrument_id, qty, price),
                equity=equity,
                max_margin_pct=limit,
            )
            if decision.allowed:
                return True
            reason = decision.reason
        self.log.warning(f"Margin: entry refused -- {reason}")
        self._margin_refusals += 1
        return False

    def _submit_long_entry(self, bar: Bar) -> None:
        """Submit a long market entry (SL/TP follow on PositionOpened)."""
        if self._post_only and self._withdraw_entries(keep_side=OrderSide.BUY):
            return  # an opposite-direction entry was resting: withdrawn, skip this bar
        if self._position_open or self._has_pending_entry():
            return

        qty = self._calculate_position_size(bar, is_long=True)
        if qty is None:
            return
        if self._post_only:
            self._send_command(self._place_entry_intent, OrderSide.BUY, qty)
            return
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.BUY,
            quantity=qty,
            time_in_force=TimeInForce.IOC,
        )
        self._send_command(self.submit_order, order)
        # SL/TP orders are submitted from on_event(PositionOpened) after fill

    def _submit_short_entry(self, bar: Bar) -> None:
        """Submit a short market entry (SL/TP follow on PositionOpened)."""
        if self._post_only and self._withdraw_entries(keep_side=OrderSide.SELL):
            return  # an opposite-direction entry was resting: withdrawn, skip this bar
        if self._position_open or self._has_pending_entry():
            return

        qty = self._calculate_position_size(bar, is_long=False)
        if qty is None:
            return
        if self._post_only:
            self._send_command(self._place_entry_intent, OrderSide.SELL, qty)
            return
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.SELL,
            quantity=qty,
            time_in_force=TimeInForce.IOC,
        )
        self._send_command(self.submit_order, order)
        # SL/TP orders are submitted from on_event(PositionOpened) after fill

    def _submit_exit(self, bar: Bar) -> None:
        """Close the open position with a reduce-only market order."""
        if not self._position_open:
            if self._post_only:
                self._withdraw_entries()  # exit signal: no entry should be resting
            return

        # Determine exit side and get actual position quantity from cache
        exit_side = OrderSide.SELL if self._position_side == OrderSide.BUY else OrderSide.BUY
        quantity = None
        positions = self.cache.positions_open(venue=self.instrument_id.venue)
        for pos in positions:
            if pos.instrument_id == self.instrument_id and pos.is_open:
                quantity = pos.quantity
                break

        if quantity is None:
            return

        # reduce_only: if a stop fills first, this order is rejected instead of
        # opening a reverse position.
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            time_in_force=TimeInForce.IOC,
            reduce_only=True,
        )
        # Exit before cancel (bead 0m4xm): a venue hold that latches between the two
        # requests must strand a cancel, never the close. The SL/TP are left to the fill:
        # a partial close keeps them sized to the remaining position (PositionChanged ->
        # _sync_protective_orders); a full close reaches PositionClosed, which cancels
        # whatever is left.
        self._send_command(self.submit_order, order)

    def _place_entry_intent(self, side: OrderSide, qty: Quantity) -> None:
        """Release point of a post-only entry intent: price the limit from the
        releasing datum (immediate mode: the current bar close), ``maker_offset_ticks``
        inside it, and send it. This is the venue call itself, not a queued one."""
        px = self._release_px if self._release_px is not None else self._last_close
        offset = self.config.maker_offset_ticks * float(self.instrument.price_increment)
        limit_px = px - offset if side == OrderSide.BUY else px + offset
        if not self._entry_margin_ok(qty, limit_px):
            return
        order = self.order_factory.limit(
            instrument_id=self.instrument_id,
            order_side=side,
            quantity=qty,
            price=self.instrument.make_price(limit_px),
            time_in_force=TimeInForce.GTC,
            post_only=True,
        )
        self._maker_bars = 0
        self.submit_order(order)

    def _queued(self, method: str) -> list:
        """Outbox entries (ts, fn, args) queued for the venue method named ``method``."""
        return [cmd for cmd in self._outbox if getattr(cmd[1], '__name__', '') == method]

    def _open_entry_orders(self) -> list:
        """Open or in-flight entry orders of this strategy that are not already being
        cancelled (NT pending-cancel, or a cancel still waiting in the outbox)."""
        seen = {cmd[2][0].client_order_id for cmd in self._queued('cancel_order')}
        out = []
        for order in (
            self.cache.orders_open(instrument_id=self.instrument_id, strategy_id=self.id)
            + self.cache.orders_inflight(instrument_id=self.instrument_id, strategy_id=self.id)
        ):
            if order.client_order_id in seen or order.is_reduce_only or order.is_pending_cancel:
                continue
            seen.add(order.client_order_id)
            out.append(order)
        return out

    def _withdraw_entries(self, keep_side: OrderSide | None = None) -> bool:
        """Cancel resting entries and drop queued entry intents (all of them, or only
        those NOT on ``keep_side``). Returns True when anything was withdrawn."""
        withdrawn = False
        for order in self._open_entry_orders():
            if keep_side is None or order.side != keep_side:
                self._send_command(self.cancel_order, order)
                withdrawn = True
        kept = [
            cmd for cmd in self._outbox
            if not (cmd[1] == self._place_entry_intent and (keep_side is None or cmd[2][0] != keep_side))
        ]
        if len(kept) != len(self._outbox):
            self._outbox = kept
            withdrawn = True
        return withdrawn

    def _drop_queued_protection(self) -> None:
        """Drop SL/TP submissions still waiting in the outbox: a maker entry can fill in
        pieces faster than the outbox releases, and a queued pair sized for the first
        piece is stale once the position grows. Callers re-arm for the whole position."""
        stale = [
            cmd for cmd in self._queued('submit_order')
            if cmd[2][0].is_reduce_only and cmd[2][0].order_type in (OrderType.STOP_MARKET, OrderType.LIMIT)
        ]
        if stale:
            self._outbox = [cmd for cmd in self._outbox if cmd not in stale]

    def _pending_maker_side(self) -> OrderSide | None:
        """Side of a resting or queued post-only entry, else None (also in market mode)."""
        if not self._post_only:
            return None
        for order in self._open_entry_orders():
            return order.side
        for _ts, fn, args in self._outbox:
            if fn == self._place_entry_intent:
                return args[0]
        return None

    def _maker_entry_bar(self) -> None:
        """Called on every primary bar: age a resting post-only entry and cancel it
        (through the outbox) once it has rested ``maker_entry_timeout_bars`` bars."""
        if not self._post_only:
            return
        orders = self._open_entry_orders()
        if not orders:
            self._maker_bars = 0
            return
        self._maker_bars += 1
        if self._maker_bars >= self.config.maker_entry_timeout_bars:
            for order in orders:
                self._send_command(self.cancel_order, order)

    def _sl_config(self, is_long: bool) -> tuple[str, str]:
        """(stop-loss type, config field prefix), per-direction override first."""
        dir_suffix = 'long' if is_long else 'short'
        sl_type = getattr(self.config, f'stop_loss_{dir_suffix}_type', None)
        if sl_type is not None:
            return sl_type, f'stop_loss_{dir_suffix}'
        return self.config.stop_loss_type, 'stop_loss'

    def _tp_config(self, is_long: bool) -> tuple[str, str]:
        """(take-profit type, config field prefix), per-direction override first."""
        dir_suffix = 'long' if is_long else 'short'
        tp_type = getattr(self.config, f'take_profit_{dir_suffix}_type', None)
        if tp_type is not None:
            return tp_type, f'take_profit_{dir_suffix}'
        return self.config.take_profit_type, 'take_profit'

    def _submit_sl_tp_orders(self, entry_price: float, side: OrderSide, qty: Quantity) -> None:
        """Submit reduce-only stop-loss and take-profit orders for a position."""
        is_long = side == OrderSide.BUY

        # Calculate and submit stop-loss order
        sl_price = self._calculate_sl_price(entry_price, is_long)
        if self._sl_config(is_long)[0] == "atr_trailing":
            best = self._trailing_best_sl
            if best is not None:
                # Re-arming (partial fill / restart) never loosens the trail
                sl_price = best if sl_price is None else (max(sl_price, best) if is_long else min(sl_price, best))
            if sl_price is not None and sl_price > 0:
                # Seed the trail with the submitted level: the first update
                # after entry may only tighten it.
                self._trailing_best_sl = sl_price
        if sl_price is not None and sl_price <= 0:
            sl_price = None  # skip invalid negative/zero price
        if sl_price is not None:
            sl_side = OrderSide.SELL if is_long else OrderSide.BUY
            sl_order = self.order_factory.stop_market(
                instrument_id=self.instrument_id,
                order_side=sl_side,
                quantity=qty,
                trigger_price=self.instrument.make_price(sl_price),
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
            self._send_command(self.submit_order, sl_order)

        # Calculate and submit take-profit order
        tp_price = self._calculate_tp_price(entry_price, is_long)
        if tp_price is not None and tp_price <= 0:
            tp_price = None  # skip invalid negative/zero price
        if tp_price is not None:
            tp_side = OrderSide.SELL if is_long else OrderSide.BUY
            tp_order = self.order_factory.limit(
                instrument_id=self.instrument_id,
                order_side=tp_side,
                quantity=qty,
                price=self.instrument.make_price(tp_price),
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
            self._send_command(self.submit_order, tp_order)

    def _protective_orders(self, include_pending: bool = False) -> list:
        """Live reduce-only SL (stop-market) / TP (limit) orders of this strategy's position; with
        ``include_pending`` also those whose cancel is still pending and those left over from an
        earlier position (they may still rest)."""
        seen = set() if include_pending else set(self.__dict__.get('_leftover', {}))
        out = []
        for order in (
            self.cache.orders_open(instrument_id=self.instrument_id, strategy_id=self.id)
            + self.cache.orders_inflight(instrument_id=self.instrument_id, strategy_id=self.id)
        ):
            if order.client_order_id in seen or (order.is_pending_cancel and not include_pending):
                continue
            seen.add(order.client_order_id)
            if order.is_reduce_only and order.order_type in (OrderType.STOP_MARKET, OrderType.LIMIT):
                out.append(order)
        return out

    def _replace_protective(self, olds: list, replacement, trail: bool = False) -> None:
        """Replace protective leg(s) ``olds`` by ``replacement``. Backtests (``protection_post_first``
        off): cancel(s) then submit, today's order -- with a venue latency model the old leg could
        otherwise still trigger after its replacement was accepted (ruling R-5wa7l-1). Paper/live:
        the replacement becomes the newest wanted leg of its kind and goes out POST first, one per
        kind at a time (``_advance_leg``), so a venue hold never strips the position of its leg.

        ``trail`` marks an ATR trail tightening: a refusal of one is never retried by the
        coalescing send (ruling R-5wa7l-2), it waits for the next tighter bar."""
        if not getattr(self.config, 'protection_post_first', False):
            for old in olds:
                self._send_command(self.cancel_order, old)
            self._send_command(self.submit_order, replacement)
            return
        self.__dict__.setdefault('_swap_next', {})[replacement.order_type] = (replacement, trail)
        self._advance_leg(replacement.order_type, tidy=True)

    def cancel_all_orders(self, instrument_id, order_side=OrderSide.NO_ORDER_SIDE,
                          client_id=None, params=None) -> None:
        """NT's cancel-all, except while this strategy has an open position on ``instrument_id``
        (5wa7l, P8/P9/P11/P12/P13): then only its NON-reduce-only orders are cancelled, by id, and
        the reduce-only SL/TP stay until the position is flat. NT's ``market_exit``, the guard's
        stopped-strategy flatten and ``on_stop`` all reach this override (MEASURED: NT's cpdef
        dispatches to it), so a venue hold between the requests can no longer strand an open
        position without its stop. Flat: NT's own cancel-all, unchanged.

        Backtests (``protection_post_first`` off) keep NT's cancel-all unconditionally: their
        venue fills an end-of-run close only after ``on_stop`` returned, so the flat check would
        leave the legs resting there and change today's order series."""
        if (getattr(self.config, 'protection_post_first', False)
                and self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)):
            mine = dict(instrument_id=instrument_id, strategy_id=self.id, side=order_side)
            for order in self.cache.orders_open(**mine) + self.cache.orders_inflight(**mine):
                if not order.is_reduce_only and not order.is_pending_cancel:
                    self._send_command(self.cancel_order, order, client_id, params)
            return
        super().cancel_all_orders(instrument_id, order_side, client_id, params)

    def _check_market_exit(self, event) -> None:
        """NT's market-exit timer, plus (paper/live, 5wa7l B3) a residual-position retry. NT re-sends
        a close only with NO open order left, which the reduce-only SL/TP kept above never give:
        a rejected first close would end the exit at its attempt limit with the position open. So
        once NT's check ran (it counts the attempt and finalizes at the limit), re-send the close
        while only protective legs work; a working close or entry cancel is still waited for, and
        so is a close NT's check itself just queued (INITIALIZED: in neither open nor inflight). A
        venue hold refuses the retry at the wire gate like any write. Flat, the legs' own cleanup
        empties the book and NT finalizes."""
        super()._check_market_exit(event)
        if not (getattr(self.config, 'protection_post_first', False) and self.is_exiting()):
            return
        for order in self.cache.orders(strategy_id=self.id):
            if not order.is_closed and not (
                order.is_reduce_only and order.order_type in (OrderType.STOP_MARKET, OrderType.LIMIT)
            ):
                return  # a close (or an entry cancel) still working
        tif, reduce_only = self.config.market_exit_time_in_force, self.config.market_exit_reduce_only
        for position in self.cache.positions_open(strategy_id=self.id):
            self._send_command(self.close_position, position, None, ['MARKET_EXIT'], tif, reduce_only)

    def _open_position(self):
        """This instrument's open position, or None."""
        for p in self.cache.positions_open(venue=self.instrument_id.venue):
            if p.instrument_id == self.instrument_id and p.is_open:
                return p
        return None

    def _legs_of(self, kind, side) -> list:
        """Every unfinished reduce-only leg of ``kind`` on ``side`` of the CURRENT position (accepted,
        in flight or being cancelled), oldest first; never one left over from an earlier position."""
        legs = {
            o.client_order_id: o
            for o in self.cache.orders_open(instrument_id=self.instrument_id, strategy_id=self.id)
            + self.cache.orders_inflight(instrument_id=self.instrument_id, strategy_id=self.id)
            if o.is_reduce_only and o.order_type == kind and o.side == side
            and o.client_order_id not in self.__dict__.get('_leftover', {})
        }
        return sorted(legs.values(), key=lambda o: o.ts_init)

    def _forget_position_legs(self) -> None:
        """Paper/live, the position closed (5wa7l): its wanted swaps die with it, and every leg of it
        still unfinished becomes a leftover. Binance may answer one after the next position opened;
        a leftover is never kept, resized or copied for that position, only cancelled."""
        for name in ('_replacing', '_swap_next', '_swap_retry'):
            self.__dict__.get(name, {}).clear()
        # every order, not NT's open/in-flight lists: a leg built but not sent yet is in neither
        self._leftover = {
            o.client_order_id: False
            for o in self.cache.orders(instrument_id=self.instrument_id, strategy_id=self.id)
            if not o.is_closed and o.is_reduce_only
            and o.order_type in (OrderType.STOP_MARKET, OrderType.LIMIT)
        }

    def _on_leg_answer(self, event) -> None:
        """Paper/live (5wa7l): the venue answered an order. Settle an in-flight replacement; else a
        newly accepted leg may make another one spare, and a leg gone (or a refused cancel) may let a
        waiting swap go. A refused cancel is not repeated -- it would loop -- except once for a
        leftover, whose first cancel the wire gate refuses if the next position opened meanwhile."""
        coid = event.client_order_id
        refused = isinstance(event, OrderCancelRejected)
        if coid in self.__dict__.get('_replacing', {}) and not refused:
            self._settle_replacement(
                coid, accepted=isinstance(event, OrderAccepted), reason=type(event).__name__
            )
            return
        leftover = self.__dict__.get('_leftover', {})
        again = refused and leftover.get(coid) is False and self._open_position() is not None
        if again:
            leftover[coid] = True
        if again or isinstance(event, OrderAccepted):
            order = self.cache.order(coid)
            if (order is not None and order.is_reduce_only and order.instrument_id == self.instrument_id
                    and order.order_type in (OrderType.STOP_MARKET, OrderType.LIMIT)):
                self._retire_spares(order)
        for kind in list(self.__dict__.get('_swap_next', {})):
            self._advance_leg(kind)

    def _leg_to_keep(self, legs, quantity):
        """The one of ``legs`` that stays when the spare ones are cancelled: resting on the venue,
        covering the most of ``quantity``, the newest of equals. None while none rests."""
        resting = [o for o in legs if o.status in (OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED)]
        return max(resting, key=lambda o: (min(o.leaves_qty, quantity), o.ts_init), default=None)

    def _retire_spares(self, order):
        """Cancel the spare legs of ``order``'s kind and return the leg that stays (None: none rests).
        The one place a protective leg is cancelled while a position is open (risk-5wa7l-2/-4): only
        RESTING legs are cancelled, and only beside a resting leg of this position that covers at
        least as much of it. An unanswered leg is left alone until its answer calls back here: a
        cancel of it could land after its acceptance, when it is the one that counts."""
        pos = self._open_position()
        resting = (OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED)
        if pos is None or (order.side == OrderSide.SELL) != (pos.side == PositionSide.LONG):
            if order.status in resting:  # accepted after its position closed: it protects nothing
                self._send_command(self.cancel_order, order)
            return None
        legs = self._legs_of(order.order_type, order.side)
        keep = self._leg_to_keep(legs, pos.quantity)
        if keep is None:
            return None
        left = [self.cache.order(coid) for coid in self.__dict__.get('_leftover', {})]
        legs += [o for o in left if o is not None and o.order_type == order.order_type]
        covered = min(keep.leaves_qty, pos.quantity)
        for o in legs:
            if o is not keep and o.status in resting and min(o.leaves_qty, pos.quantity) <= covered:
                self._send_command(self.cancel_order, o)
        return keep

    def _advance_leg(self, kind, tidy: bool = False) -> None:
        """Paper/live swap of protective leg ``kind`` (5wa7l): at most ONE replacement per kind is in
        flight, counted from the moment it is built. A newer resize only overwrites the wanted leg in
        ``_swap_next``; it is sent once the in-flight one settled and this position has no second leg
        of the kind left (resting, in flight or being cancelled), sized to the position open at that
        moment, so at most two legs of a kind exist (one covering, one in flight). A position change
        (``tidy``) that finds two resting (a refused cancel) first retires the spare one."""
        if any(k == kind for k, _trail in self.__dict__.setdefault('_replacing', {}).values()):
            return  # one in flight: it settles first
        entry = self.__dict__.setdefault('_swap_next', {}).get(kind)
        if entry is None:
            return
        want, trail = entry
        pos = self._open_position()
        if pos is None or (want.side == OrderSide.SELL) != (pos.side == PositionSide.LONG):
            self._swap_next.pop(kind, None)  # flat (or flipped): nothing left to protect
            return
        legs = self._legs_of(kind, want.side)
        if any(o.is_pending_cancel for o in legs):
            return  # its OrderCanceled (or refused cancel) calls back
        if len(legs) > 1:
            if tidy:
                self._retire_spares(legs[-1])
            return
        del self._swap_next[kind]
        retry = kind in self.__dict__.setdefault('_swap_retry', set())
        self._swap_retry.discard(kind)
        if kind == OrderType.STOP_MARKET and legs:
            # INV-T: only a trail tighter than the resting stop, with no exit close out, moves the
            # trigger. Anything else -- a resize, a trail that lost to the close (B2) or to a
            # tighter accepted one -- keeps the RESTING stop's trigger, never an unsettled or
            # refused trail's (B1); only its size may still change.
            rest = legs[0]
            if want.side == OrderSide.SELL:
                tighter = want.trigger_price > rest.trigger_price
            else:
                tighter = want.trigger_price < rest.trigger_price
            if not (trail and tighter and not self._exit_close_open()):
                want, trail = rest, False
        if legs and legs[0].leaves_qty == pos.quantity and (
            legs[0].trigger_price == want.trigger_price if kind == OrderType.STOP_MARKET else legs[0].price == want.price
        ):
            return  # the resting leg already is the wanted one
        replacement = want
        if want.status != OrderStatus.INITIALIZED or want.quantity != pos.quantity:
            replacement = self._clone_leg(want, pos.quantity)
        self._replacing[replacement.client_order_id] = (kind, trail)
        if not trail and retry:
            self._swap_retry.add(kind)  # this send IS the retry: a second refusal stops here
        self._send_command(self.submit_order, replacement)
        if replacement.status == OrderStatus.ACCEPTED:  # a synchronous venue already answered
            self._settle_replacement(replacement.client_order_id, accepted=True)

    def _clone_leg(self, proto, quantity):
        """A fresh reduce-only GTC leg like ``proto`` (side, price) for ``quantity``."""
        if proto.order_type == OrderType.STOP_MARKET:
            return self.order_factory.stop_market(
                instrument_id=self.instrument_id,
                order_side=proto.side,
                quantity=quantity,
                trigger_price=proto.trigger_price,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
        return self.order_factory.limit(
            instrument_id=self.instrument_id,
            order_side=proto.side,
            quantity=quantity,
            price=proto.price,
            time_in_force=TimeInForce.GTC,
            reduce_only=True,
        )

    def _settle_replacement(self, coid, accepted: bool, reason: str = '') -> None:
        """The venue answered the in-flight replacement ``coid``. Accepted: cancel the legs it makes
        spare -- or itself, when the position closed or grew back meanwhile so that an older resting
        leg covers more of it. Refused: keep the legs, say so, roll a refused trail back to the stop
        that still rests. A refused RESIZE is retried once for the newest wanted size; a refused TRAIL
        is not (ruling R-5wa7l-2) -- it waits for the next tighter bar. Either way a waiting swap of
        the kind may go next."""
        record = self.__dict__.setdefault('_replacing', {}).pop(coid, None)
        if record is None:
            return
        kind, trail = record
        order = self.cache.order(coid)
        others = [o for o in self._legs_of(kind, order.side) if o.client_order_id != coid and not o.is_pending_cancel]
        retries = self.__dict__.setdefault('_swap_retry', set())
        if accepted:
            retries.discard(kind)
            if self._retire_spares(order) is order and trail:
                self._trailing_best_sl = float(order.trigger_price)  # INV-T: the accepted trail rests
        else:
            kept = ", ".join(str(old.client_order_id) for old in others) or "none"
            self.log.warning(f"Protection: replacement {coid} not accepted ({reason}); kept {kept}")
            for old in others:
                if old.order_type == OrderType.STOP_MARKET and getattr(self, '_trailing_best_sl', None) is not None:
                    self._trailing_best_sl = float(old.trigger_price)
            if trail:
                retries.discard(kind)  # a refused trail waits for the next tighter bar, no retry
            elif kind in retries:
                retries.discard(kind)  # the retry was refused too: wait for the next position change
            else:
                retries.add(kind)
                self.__dict__.setdefault('_swap_next', {}).setdefault(kind, (order, False))
        self._advance_leg(kind)

    def _sync_protective_orders(self, pos) -> None:
        """Size SL/TP to the full open position: re-arm if none, else replace (POST first, cancel
        once accepted) any order whose remaining quantity differs (prices are kept)."""
        orders = self._protective_orders()
        # Queued SL/TP sized for an earlier fill are stale once the position grows
        # (maker partials, GTC market splits). Drop them and re-arm the whole position.
        self._drop_queued_protection()
        if getattr(self, '_post_only', False):  # getattr: hand-built strategy stubs lack the flag
            # post_only only: in market mode a queued cancel must not hide an order we
            # still have to replace (an asymmetric partial exit would leave the position
            # without its SL).
            queued = {cmd[2][0].client_order_id for cmd in self._queued('cancel_order')}
            orders = [o for o in orders if o.client_order_id not in queued]
        if not orders:
            entry_side = OrderSide.BUY if pos.side == PositionSide.LONG else OrderSide.SELL
            self._submit_sl_tp_orders(float(pos.avg_px_open), entry_side, pos.quantity)
            return
        for order in orders:
            if order.leaves_qty == pos.quantity:
                continue
            if order.order_type == OrderType.STOP_MARKET:
                replacement = self.order_factory.stop_market(
                    instrument_id=self.instrument_id,
                    order_side=order.side,
                    quantity=pos.quantity,
                    trigger_price=order.trigger_price,
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                )
            else:
                replacement = self.order_factory.limit(
                    instrument_id=self.instrument_id,
                    order_side=order.side,
                    quantity=pos.quantity,
                    price=order.price,
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                )
            self._replace_protective([order], replacement)

    def _ensure_protection(self) -> bool:
        """Restart recovery: give an adopted open position its SL/TP.

        Returns False (caller retries on the first ready bar) while ATR-based
        levels cannot be computed yet.
        """
        self._rearm_protection = False
        pos = None
        for p in self.cache.positions_open(venue=self.instrument_id.venue):
            if p.instrument_id == self.instrument_id and p.is_open:
                pos = p
                break
        if pos is None:
            return True
        is_long = pos.side == PositionSide.LONG
        existing = self._protective_orders()
        for order in existing:
            if order.order_type == OrderType.STOP_MARKET and self._sl_config(is_long)[0] == "atr_trailing":
                self._trailing_best_sl = float(order.trigger_price)
        if existing:
            self._sync_protective_orders(pos)
            return True
        uses_atr = (
            self._sl_config(is_long)[0] in ("atr_fixed", "atr_trailing")
            or self._tp_config(is_long)[0] in ("atr_fixed", "risk_reward")
        )
        if uses_atr and not self._indicators_ready():
            self.log.warning(
                f"Recovered open {pos.side} position {pos.quantity} has no SL/TP; "
                "re-arming once indicators are ready"
            )
            return False
        self.log.warning(f"Recovered open {pos.side} position {pos.quantity} has no SL/TP; re-arming")
        self._sync_protective_orders(pos)
        return True

    def _calculate_sl_price(self, entry_price: float, is_long: bool) -> float | None:
        """Calculate stop-loss price based on config type (per-direction aware)."""
        sl_type, prefix = self._sl_config(is_long)
        if sl_type == "fixed_pct":
            pct = getattr(self.config, f'{prefix}_percent')
            if is_long:
                return entry_price * (1 - pct / 100)
            else:
                return entry_price * (1 + pct / 100)
        elif sl_type in ("atr_fixed", "atr_trailing"):
            sl_ind = getattr(self.config, f'{prefix}_indicator', None)
            if sl_ind is None:
                return None
            atr_value = self._get_indicator_value(sl_ind)
            multiplier = getattr(self.config, f'{prefix}_atr_multiplier')
            if is_long:
                return entry_price - atr_value * multiplier
            else:
                return entry_price + atr_value * multiplier
        elif sl_type == "signal_level":
            return self._signal_level_px('sl', is_long)
        return None

    def _exit_close_open(self) -> bool:
        """This strategy has a reduce-only MARKET order that has not ended yet.

        INITIALIZED counts: the live risk engine is queued, so the close this bar's exit
        just submitted is already in the cache when the trail runs right after it. An
        unanswered (SUBMITTED) or unfilled (ACCEPTED) close counts too. (5wa7l, B2.)
        """
        for order in self.cache.orders(instrument_id=self.instrument_id, strategy_id=self.id):
            if (not order.is_closed and order.is_reduce_only
                    and order.order_type == OrderType.MARKET):
                return True
        return False

    def _update_trailing_stop(self, bar: Bar) -> None:
        """Move the trailing stop only in the favorable direction (never loosens)."""
        if not self._position_open:
            return
        # 5wa7l (B2), paper/live only: while this strategy's own reduce-only market close is
        # still out, the close owns the exit -- a trail move now would cancel the stop ahead
        # of an unanswered close. The trail resumes on the first bar after the close ended
        # without a fill. Backtests keep today's fills (B3, ruling R-5wa7l-1).
        post_first = getattr(self.config, 'protection_post_first', False)
        if post_first and self._exit_close_open():
            return
        is_long = self._position_side == OrderSide.BUY
        sl_type, prefix = self._sl_config(is_long)
        if sl_type != "atr_trailing":
            return
        sl_ind = getattr(self.config, f'{prefix}_indicator', None)
        if sl_ind is None:
            return
        # A stop still on its way (repair's SUBMITTED stop, or one being cancelled) is the
        # position's stop: moving the trail now would send a second one (gg36l).
        for order in self.cache.orders_inflight(
                instrument_id=self.instrument_id, strategy_id=self.id):
            if order.is_reduce_only and order.order_type == OrderType.STOP_MARKET:
                return
        atr_value = self._get_indicator_value(sl_ind)
        multiplier = getattr(self.config, f'{prefix}_atr_multiplier')
        current_price = float(bar.close.as_double())
        best = self._trailing_best_sl
        if is_long:
            new_sl = current_price - atr_value * multiplier
            if best is not None and new_sl <= best:
                return  # SL hasn't improved
        else:
            new_sl = current_price + atr_value * multiplier
            if best is not None and new_sl >= best:
                return  # SL hasn't improved
        if new_sl <= 0:
            return  # skip invalid negative/zero price
        if not post_first:
            self._trailing_best_sl = new_sl
        # Paper/live: replace the stop POST first and cancel the old leg only once the venue
        # accepted it (5wa7l): a hold between the two writes must strand a cancel, never the
        # leg. The best level moves only when the venue accepts the new stop (INV-T); while one
        # trail is out a tighter bar just takes the waiting slot (``_advance_leg``).
        stops = [o for o in self._protective_orders() if o.order_type == OrderType.STOP_MARKET]
        positions = self.cache.positions_open(venue=self.instrument_id.venue)
        for pos in positions:
            if pos.instrument_id == self.instrument_id and pos.is_open:
                sl_side = OrderSide.SELL if is_long else OrderSide.BUY
                sl_order = self.order_factory.stop_market(
                    instrument_id=self.instrument_id,
                    order_side=sl_side,
                    quantity=pos.quantity,
                    trigger_price=self.instrument.make_price(new_sl),
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                )
                self._replace_protective(stops, sl_order, trail=True)
                break

    def _calculate_tp_price(self, entry_price: float, is_long: bool) -> float | None:
        """Calculate take-profit price based on config type (per-direction aware)."""
        tp_type, prefix = self._tp_config(is_long)
        if tp_type == "fixed_pct":
            pct = getattr(self.config, f'{prefix}_percent')
            if is_long:
                return entry_price * (1 + pct / 100)
            else:
                return entry_price * (1 - pct / 100)
        elif tp_type == "atr_fixed":
            tp_ind = getattr(self.config, f'{prefix}_indicator', None)
            if tp_ind is None:
                return None
            atr_value = self._get_indicator_value(tp_ind)
            multiplier = getattr(self.config, f'{prefix}_atr_multiplier')
            if is_long:
                return entry_price + atr_value * multiplier
            else:
                return entry_price - atr_value * multiplier
        elif tp_type == "risk_reward":
            sl_price = self._calculate_sl_price(entry_price, is_long)
            if sl_price is not None:
                sl_distance = abs(entry_price - sl_price)
                ratio = getattr(self.config, f'{prefix}_risk_reward')
                if is_long:
                    return entry_price + sl_distance * ratio
                else:
                    return entry_price - sl_distance * ratio
        elif tp_type == "signal_level":
            return self._signal_level_px('tp', is_long)
        return None

    def _skip_entry(self, reason: str, msg: str) -> None:
        """Count a skipped entry; log the 1st, 2nd, 4th, 8th ... per reason (vibe-quant-jgr32)."""
        count = self._sizing_skips.get(reason, 0) + 1
        self._sizing_skips[reason] = count
        if count & (count - 1) == 0:
            self.log.warning(msg if count == 1 else f"{msg} [{count} skips: {reason}]")

    def _sizing_atr_value(self) -> float | None:
        """The sizing ATR including the bar being handled (NT updates registered indicators
        before on_bar; the bar has closed, the entry fills on a later datum), or None while
        it warms up. The fast tier replaces this with its per-bar record of the same ATR."""
        atr = self._sizing_atr
        if atr is None or not atr.initialized:
            return None
        return float(atr.value)

    def _calculate_position_size(self, bar: Bar, is_long: bool = True) -> Quantity | None:
        """Risk-based size, rounded DOWN to the size increment.

        sizing_mode "risk": the risk budget divides by the stop-loss distance; "atr": by
        ATR(sizing_atr_period) * sizing_atr_multiplier (skipped while the ATR warms up).

        Returns None -- entry skipped and logged, never a fixed fallback
        quantity -- when the account/equity/price is unusable or the size
        cannot satisfy the instrument minimums within max_position_pct.
        """
        account = self.cache.account_for_venue(self.instrument_id.venue)
        if account is None:
            self._skip_entry("no_account", "Sizing: no account for venue yet -- entry skipped")
            return None

        # Equity in the settlement currency (USDT for USDT-M perps), never
        # whichever wallet currency happens to be listed first.
        ccy = self.instrument.get_settlement_currency()
        balance = account.balance_total(ccy)
        equity = float(balance) if balance is not None else 0.0
        ledger = getattr(self, '_cost_ledger', None)
        if ledger is not None:
            # Backtests size on the costed balance: NT's minus the funding/slippage it never
            # booked, paid through this bar (paper/live install no ledger and read the venue).
            equity -= ledger.paid_through(
                int(bar.ts_init), self.cache.positions_open(venue=self.instrument_id.venue)
            )
        if equity <= 0:
            self._skip_entry("no_equity", f"Sizing: no positive {ccy} equity ({equity}) -- entry skipped")
            return None

        price = float(bar.close)
        if price <= 0:
            self._skip_entry("invalid_price", f"Sizing: invalid price {price} -- entry skipped")
            return None

        # signal_level stop/target: snapshot the levels on this bar; an invalid level skips the entry
        if getattr(self, '_signal_levels_on', False) and not self._take_levels(bar, is_long):
            return None

        # Fixed fractional sizing: risk_per_trade % of equity
        risk_pct = getattr(self.config, 'risk_per_trade', 0.02)
        risk_amount = equity * risk_pct

        if getattr(self.config, 'sizing_mode', 'risk') == 'atr':
            atr = self._sizing_atr_value()
            if atr is None:
                self._skip_entry(
                    "atr_warmup",
                    f"Sizing: ATR({self.config.sizing_atr_period}) not warmed up -- entry skipped",
                )
                return None
            stop_distance = atr * self.config.sizing_atr_multiplier
            if stop_distance <= 0:
                self._skip_entry("atr_zero", f"Sizing: ATR is {atr} -- entry skipped")
                return None
        else:
            # Use stop loss distance if available, otherwise use 2% of price
            sl_price = self._calculate_sl_price(price, is_long)
            if sl_price is not None and sl_price > 0:
                stop_distance = abs(price - sl_price)
            else:
                stop_distance = price * 0.02  # 2% default stop distance

            if stop_distance <= 0:
                stop_distance = price * 0.02

        # Size = risk_amount / stop_distance, capped at max_position_pct of equity
        raw_size = risk_amount / stop_distance
        max_pos_pct = getattr(self.config, 'max_position_pct', 0.5)
        max_size = (equity * max_pos_pct) / price
        final_size = min(raw_size, max_size)
        if final_size <= 0:
            self._skip_entry(
                "non_positive_size", f"Sizing: non-positive size {final_size} -- entry skipped"
            )
            return None

        # Instrument minimum: clamp up only while it stays within max_position_pct
        min_qty = self.instrument.min_quantity
        if min_qty is not None and final_size < float(min_qty):
            if float(min_qty) > max_size:
                self._skip_entry(
                    "min_qty_cap",
                    f"Sizing: min quantity {min_qty} exceeds max_position_pct cap "
                    f"{max_size:.8f} -- entry skipped",
                )
                return None
            final_size = float(min_qty)

        try:
            qty = self.instrument.make_qty(final_size, round_down=True)
        except ValueError:
            self._skip_entry(
                "size_increment",
                f"Sizing: {final_size} rounds below the size increment -- entry skipped",
            )
            return None
        min_notional = self.instrument.min_notional
        if min_notional is not None and float(qty) * price < float(min_notional):
            self._skip_entry(
                "min_notional",
                f"Sizing: notional {float(qty) * price:.2f} below minimum {min_notional} -- entry skipped",
            )
            return None
        return qty

    def _sync_position_state(self) -> None:
        """Sync position tracking state from cache."""
        positions = self.cache.positions_open(venue=self.instrument_id.venue)
        for pos in positions:
            if pos.instrument_id == self.instrument_id and pos.is_open:
                self._position_open = True
                self._position_side = OrderSide.BUY if pos.side == PositionSide.LONG else OrderSide.SELL
                return
        self._position_open = False
        self._position_side = None

    def _maybe_delay_validation_action(self, action: str) -> bool:
        """Defer an entry/exit by one bar so it fills at the next bar close, not the
        signal bar's close. Screening/discovery set execution_delay_probability=1.0
        (always defer -> no same-bar look-ahead); sub-5m validation sets 0.3 for
        partial degradation. prob >= 1.0 skips the RNG to stay deterministic."""
        delay_prob = getattr(self.config, 'execution_delay_probability', 0.0)
        if delay_prob <= 0.0:
            return False
        if self._pending_validation_action is not None:
            return False
        if delay_prob < 1.0 and self._delay_rng.random() >= delay_prob:
            return False
        self._pending_validation_action = action
        return True

    def _dispatch_pending_validation_action(self, bar: Bar) -> bool:
        """Execute a delayed validation action on the next primary bar."""
        action = self._pending_validation_action
        if action is None:
            return False
        self._pending_validation_action = None
        if action == 'long_entry':
            self._submit_long_entry(bar)
        elif action == 'short_entry':
            self._submit_short_entry(bar)
        elif action == 'exit':
            self._submit_exit(bar)
        return True
    '''
)


# ---------------------------------------------------------------------------
# position_mode: reverse (opt-in; design-v2 section 3.1)
#
# Emitted ONLY when the DSL sets ``position_mode``. The reverse variants below are derived from
# the legacy templates by exact, counted substitutions, so every strategy without the key
# compiles byte-identically (tests/unit/test_compiler_golden_source.py) and a drift in a legacy
# template fails loudly at import time instead of silently dropping the reversal hook.
# ---------------------------------------------------------------------------


def _swap_once(lines: tuple[str, ...], old: str, new: str) -> tuple[str, ...]:
    """Replace the multi-line block ``old`` (which must occur exactly once) with ``new``."""
    text = "\n".join(lines)
    if text.count(old) != 1:
        msg = f"reverse template anchor found {text.count(old)}x, expected 1: {old!r}"
        raise AssertionError(msg)
    return tuple(text.replace(old, new).splitlines())


REVERSAL_INTENT_LINES: tuple[str, ...] = _lines(
    '''
    class ReversalIntent(NamedTuple):
        """A reversal waiting for its exit fill: the new side, its size (fixed on the signal
        bar), the id of the reduce-only exit that must close the old position, and when."""

        side: OrderSide
        qty: Quantity
        exit_id: ClientOrderId
        position_id: PositionId
        created_ts: int
    '''
)

REVERSE_INIT_LINES: tuple[str, ...] = _lines(
    """
    # position_mode "reverse": the pending reversal and how many were abandoned
    self._intent: ReversalIntent | None = None
    self._reverse_dropped = 0
    """
)

ON_START_REVERSE_LINES: tuple[str, ...] = _lines(
    """
    if self._post_only:
        # the reversal entry is a market order sent on the exit fill; a resting maker entry
        # has no such instant
        raise ValueError("position_mode='reverse' needs entry_order='market', not 'post_only'")
    """
)

REVERSE_BAR_LINES: tuple[str, ...] = _lines(
    """
    # position_mode "reverse": a reversal whose exit has not filled by this bar is abandoned
    self._expire_reversal(bar)
    """
)

REVERSE_METHODS_LINES: tuple[str, ...] = _lines(
    '''
    def _begin_reverse(self, bar: Bar, new_side: OrderSide) -> None:
        """An entry signal for ``new_side`` while a position is open (position_mode "reverse").

        Same side: nothing. Opposite side: size the new side on this bar (an unsizeable entry
        keeps the position), cancel the old protection by id, queue a reduce-only IOC exit and
        remember the new entry as a ReversalIntent. The entry itself is sent from
        on_event(PositionClosed), on the exit's own fill instant.
        """
        if self._intent is not None or self._position_side == new_side:
            return  # a reversal is already pending / the position already has this side
        qty = self._calculate_position_size(bar, is_long=new_side == OrderSide.BUY)
        if qty is None:
            return
        pos = None
        for p in self.cache.positions_open(venue=self.instrument_id.venue):
            if p.instrument_id == self.instrument_id and p.is_open:
                pos = p
                break
        if pos is None:
            return
        self._drop_queued_protection()
        for order in self._protective_orders():
            self._send_command(self.cancel_order, order)
        exit_order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.SELL if pos.side == PositionSide.LONG else OrderSide.BUY,
            quantity=pos.quantity,
            time_in_force=TimeInForce.IOC,
            reduce_only=True,
        )
        # stored BEFORE sending: with no outbox the exit can fill, and PositionClosed arrive,
        # inside the send itself
        self._intent = ReversalIntent(
            new_side, qty, exit_order.client_order_id, pos.id, int(bar.ts_init)
        )
        self._send_command(self.submit_order, exit_order)

    def _reverse_on_closed(self, event) -> bool:
        """PositionClosed of this instrument. True = the close was the reversal's own exit
        (the entry is sent here, or refused and the strategy stays flat), so the caller skips
        its broad cancel_all_orders: the old protection was cancelled by id and a broad cancel
        sent after the new side's orders could remove them."""
        intent, self._intent = self._intent, None  # consumed before anything is submitted
        if intent is None:
            return False
        if event.closing_order_id != intent.exit_id:
            # a stop / target / liquidation closed the position first
            self._reverse_dropped += 1
            self.log.warning(
                f"Reverse: position {intent.position_id} closed by {event.closing_order_id}, "
                f"not the reversal exit -- no {intent.side.name} entry"
            )
            return False
        if not self._entry_margin_ok(intent.qty, float(event.avg_px_close)):
            return True  # flat; _entry_margin_ok counted the refusal
        self._bars_in_trade = 0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.instrument_id,
                order_side=intent.side,
                quantity=intent.qty,
                time_in_force=TimeInForce.IOC,
            )
        )
        return True

    def _expire_reversal(self, bar: Bar) -> None:
        """A reversal whose exit is finished (or never reached the venue) by the next primary bar
        without closing the position (partial IOC fill, rejected exit) is abandoned; a leftover
        position gets its protection back. An exit still in flight under venue latency keeps the
        intent: its fill arrives after this bar."""
        intent = self._intent
        if intent is None or int(bar.ts_init) <= intent.created_ts:
            return
        exit_order = self.cache.order(intent.exit_id)
        if exit_order is not None and not exit_order.is_closed:
            return
        self._intent = None
        self._reverse_dropped += 1
        self.log.warning(f"Reverse: exit {intent.exit_id} did not close the position -- reversal abandoned")
        if self._position_open and not self._ensure_protection():
            self._rearm_protection = True
    '''
)

_GUARD_LONG = (
    "    if self._post_only and self._withdraw_entries(keep_side=OrderSide.BUY):\n"
    "        return  # an opposite-direction entry was resting: withdrawn, skip this bar\n"
    "    if self._position_open or self._has_pending_entry():\n"
    "        return"
)
_GUARD_SHORT = _GUARD_LONG.replace("OrderSide.BUY", "OrderSide.SELL")


def _reverse_guard(old: str, side: str) -> str:
    return old.replace(
        "    if self._position_open or self._has_pending_entry():\n        return",
        f"    if self._position_open:\n        self._begin_reverse(bar, OrderSide.{side})\n        return\n"
        "    if self._has_pending_entry():\n        return",
    )


ORDER_METHODS_REVERSE_LINES: tuple[str, ...] = (
    *_swap_once(
        _swap_once(ORDER_METHODS_LINES, _GUARD_LONG, _reverse_guard(_GUARD_LONG, "BUY")),
        _GUARD_SHORT,
        _reverse_guard(_GUARD_SHORT, "SELL"),
    ),
    "",
    *REVERSE_METHODS_LINES,
)

ON_EVENT_REVERSE_LINES: tuple[str, ...] = _swap_once(
    ON_EVENT_LINES,
    "            self._send_command(self.cancel_all_orders, self.instrument_id)\n    elif isinstance(event, OrderFilled):",
    "            if not self._reverse_on_closed(event):\n"
    "                self._send_command(self.cancel_all_orders, self.instrument_id)\n"
    "    elif isinstance(event, OrderFilled):",
)

ON_STOP_REVERSE_LINES: tuple[str, ...] = _swap_once(
    ON_STOP_LINES,
    "    ledger = getattr(self, '_cost_ledger', None)",
    "    self._intent = None\n    ledger = getattr(self, '_cost_ledger', None)",
)

ON_RESET_REVERSE_LINES: tuple[str, ...] = (*ON_RESET_LINES, "    self._intent = None")


# ---------------------------------------------------------------------------
# signal_level stops and targets (opt-in; design-v2 section 3.2)
#
# Emitted ONLY when a directional stop/target has type "signal_level". The legacy templates carry just
# the three dead branches that call ``_signal_level_px`` / ``_take_levels`` (a signal_level type cannot
# occur without the methods below); every other line is derived by exact, counted substitutions like the
# reverse variants above, so a strategy without the type compiles byte-identically otherwise.
#
# A level snapshot is (stop, target) -- ``None`` for a side that is not signal_level -- taken on the SUBMIT
# bar inside ``_calculate_position_size`` into ``_pending_levels``; PositionOpened hands it to
# ``_levels`` (the position lifecycle owns it), and every re-arm reads it, never recomputes.
# ---------------------------------------------------------------------------

SIGNAL_LEVEL_INIT_LINES: tuple[str, ...] = _lines(
    """
    # signal_level stop/target: the level snapshot of the entry being sized (pending) and of the open
    # position (owned from PositionOpened until PositionClosed); refreshes rejected for invalid levels
    self._signal_levels_on = True
    self._pending_levels: tuple[float | None, float | None] | None = None
    self._levels: tuple[float | None, float | None] | None = None
    self._refresh_invalid = 0
    self._sizing_now = False
    """
)

ON_START_SIGNAL_LEVEL_LINES: tuple[str, ...] = _lines(
    """
    if self._post_only:
        # the levels belong to the market entry that fills the position they protect
        raise ValueError("signal_level stops/targets need entry_order='market', not 'post_only'")
    """
)

SIGNAL_LEVEL_METHODS_LINES: tuple[str, ...] = _lines(
    '''
    def _read_levels(self, bar: Bar, is_long: bool) -> tuple[float | None, float | None] | None:
        """The (stop, target) levels of the entry side on ``bar``: None per side that is not a
        signal_level, None overall when ANY configured level is invalid. A level is valid when it is
        finite, > 0, still > 0 after rounding to the tick, and strictly on the correct side of the
        bar close (long: stop < close < target; short: target < close < stop)."""
        close = float(bar.close)
        out: list[float | None] = []
        for which, (kind, prefix) in (('sl', self._sl_config(is_long)), ('tp', self._tp_config(is_long))):
            if kind != "signal_level":
                out.append(None)
                continue
            raw = float(self._get_indicator_value(getattr(self.config, f'{prefix}_indicator')))
            if not 0.0 < raw < float('inf'):  # NaN, inf, zero and negative all fail
                return None
            try:
                px = float(self.instrument.make_price(raw))
            except (ValueError, OverflowError):
                return None
            below_close = (which == 'sl') == is_long
            if px <= 0.0 or (px >= close if below_close else px <= close):
                return None
            out.append(px)
        return out[0], out[1]

    def _take_levels(self, bar: Bar, is_long: bool) -> bool:
        """Snapshot the entry side's levels into ``_pending_levels`` (sizing calls this on the submit
        bar). False = an invalid level: the entry is skipped (``level_invalid``), never a fixed fallback."""
        self._pending_levels = None
        levels = self._read_levels(bar, is_long)
        if levels is None:
            self._skip_entry("level_invalid", "Sizing: a signal_level stop/target is invalid -- entry skipped")
            return False
        self._pending_levels = levels
        return True

    def _signal_level_px(self, which: str, is_long: bool) -> float:
        """The snapshot price of the stop ('sl') or target ('tp'). Only the entry being sized (inside
        ``_calculate_position_size``) reads the pending snapshot; every protection read -- arming, re-arming,
        a partial-fill resize -- gets the open position's own. A position with no snapshot (adopted after a
        restart) cannot be re-armed."""
        levels = self._pending_levels if self._sizing_now else self._levels
        if levels is None:
            raise RuntimeError("signal_level protection cannot re-arm an adopted position")
        return levels[0 if which == 'sl' else 1]

    def _calculate_position_size(self, bar: Bar, is_long: bool = True) -> Quantity | None:
        """``_size_entry`` with the snapshot bracketed: it is readable as the pending one only while sizing,
        and a refused entry (any ``None``) leaves no snapshot behind."""
        self._sizing_now = True
        try:
            qty = self._size_entry(bar, is_long)
        finally:
            self._sizing_now = False
        if qty is None:
            self._pending_levels = None
        return qty

    def _require_level_legs(self, is_long: bool, existing: list) -> None:
        """Restart recovery of an adopted position that has no snapshot: every configured signal_level leg
        must still be on the venue (it is kept, or resized at its own price). A missing one cannot be
        rebuilt from a level nobody remembers."""
        if self._levels is not None:
            return
        present = {o.order_type for o in existing} | {
            cmd[2][0].order_type for cmd in self._queued('submit_order') if cmd[2][0].is_reduce_only
        }
        for (kind, _prefix), order_type in (
            (self._sl_config(is_long), OrderType.STOP_MARKET),
            (self._tp_config(is_long), OrderType.LIMIT),
        ):
            if kind == "signal_level" and order_type not in present:
                raise RuntimeError("signal_level protection cannot re-arm an adopted position")

    def _sync_protective_orders(self, pos) -> None:
        """Size the protection to the whole open position at the snapshot prices. Queued SL/TP submits
        are dropped (sized for an earlier quantity) and re-queued for the whole position; a queued pair
        (a refresh) is the newest intent of its leg, so it replaces the live order it is already
        cancelling instead of that order being cloned at its old price. No leg anywhere: re-arm."""
        queued = [
            cmd[2][0] for cmd in self._queued('submit_order')
            if cmd[2][0].is_reduce_only and cmd[2][0].order_type in (OrderType.STOP_MARKET, OrderType.LIMIT)
        ]
        self._drop_queued_protection()
        cancelling = {cmd[2][0].client_order_id for cmd in self._queued('cancel_order')}
        live = {o.order_type: o for o in self._protective_orders()}
        legs = {**live, **{o.order_type: o for o in queued}}
        if not legs:
            entry_side = OrderSide.BUY if pos.side == PositionSide.LONG else OrderSide.SELL
            self._submit_sl_tp_orders(float(pos.avg_px_open), entry_side, pos.quantity)
            return
        for order_type in (OrderType.STOP_MARKET, OrderType.LIMIT):
            leg = legs.get(order_type)
            if leg is None:
                continue
            old = live.get(order_type)
            if leg is old and old.leaves_qty == pos.quantity:
                continue
            if order_type == OrderType.STOP_MARKET:
                replacement = self.order_factory.stop_market(
                    instrument_id=self.instrument_id,
                    order_side=leg.side,
                    quantity=pos.quantity,
                    trigger_price=leg.trigger_price,
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                )
            else:
                replacement = self.order_factory.limit(
                    instrument_id=self.instrument_id,
                    order_side=leg.side,
                    quantity=pos.quantity,
                    price=leg.price,
                    time_in_force=TimeInForce.GTC,
                    reduce_only=True,
                )
            olds = [] if old is None or old.client_order_id in cancelling else [old]
            self._replace_protective(olds, replacement)

    def _refresh_levels(self, bar: Bar, is_long: bool) -> None:
        """refresh_on_signal: a same-side entry signal while that side is open. Valid new levels replace
        the protection (queued submits dropped, old orders cancelled by id, a new pair queued: it takes
        effect at the next release datum; a later refresh supersedes an earlier queued one). Invalid
        levels keep the old protection and count in ``_refresh_invalid``."""
        pos = None
        for p in self.cache.positions_open(venue=self.instrument_id.venue):
            if p.instrument_id == self.instrument_id and p.is_open:
                pos = p
                break
        if pos is None or (pos.side == PositionSide.LONG) != is_long:
            return  # a deferred refresh whose position closed (or flipped side) meanwhile
        levels = self._read_levels(bar, is_long)
        if levels is None:
            self._refresh_invalid += 1
            self.log.warning("Refresh: a signal_level stop/target is invalid -- old protection kept")
            return
        self._levels = levels
        self._drop_queued_protection()
        queued = {cmd[2][0].client_order_id for cmd in self._queued('cancel_order')}
        for order in self._protective_orders():
            if order.client_order_id not in queued:
                self._send_command(self.cancel_order, order)
        self._submit_sl_tp_orders(
            float(pos.avg_px_open), OrderSide.BUY if is_long else OrderSide.SELL, pos.quantity
        )
    '''
)

_LEVELS_TYPE = "tuple[float | None, float | None] | None"

REVERSAL_INTENT_SIGNAL_LEVEL_LINES: tuple[str, ...] = _swap_once(
    REVERSAL_INTENT_LINES,
    "    created_ts: int",
    f"    created_ts: int\n    levels: {_LEVELS_TYPE}  # signal_level snapshot taken on the reversal's submit bar",
)


def _drop_method(lines: tuple[str, ...], name: str) -> tuple[str, ...]:
    """Remove the method ``name`` (which must occur exactly once, at column 0)."""
    text = "\n".join(lines)
    head = f"def {name}("
    if text.count(head) != 1:
        msg = f"template method {name} found {text.count(head)}x, expected 1"
        raise AssertionError(msg)
    start = text.index(head)
    nxt = text.find("\ndef ", start + 1)
    return tuple((text[:start] + (text[nxt + 1 :] if nxt != -1 else "")).splitlines())


def _signal_level_order_methods(lines: tuple[str, ...]) -> tuple[str, ...]:
    """The order methods of a strategy with a signal_level stop/target: sizing is bracketed, protection
    sync and adopted-position recovery know the snapshot, and a deferred refresh is dispatched."""
    lines = _swap_once(
        lines,
        "def _calculate_position_size(self, bar: Bar, is_long: bool = True) -> Quantity | None:",
        "def _size_entry(self, bar: Bar, is_long: bool = True) -> Quantity | None:",
    )
    lines = _drop_method(lines, "_sync_protective_orders")
    lines = _swap_once(
        lines,
        "    if existing:\n        self._sync_protective_orders(pos)\n        return True",
        "    self._require_level_legs(is_long, existing)\n"
        "    if existing:\n        self._sync_protective_orders(pos)\n        return True",
    )
    lines = _swap_once(
        lines,
        "    elif action == 'exit':\n        self._submit_exit(bar)\n    return True",
        "    elif action == 'exit':\n        self._submit_exit(bar)\n"
        "    elif action == 'long_refresh':\n        self._refresh_levels(bar, True)\n"
        "    elif action == 'short_refresh':\n        self._refresh_levels(bar, False)\n    return True",
    )
    return (*lines, "", *SIGNAL_LEVEL_METHODS_LINES)


ORDER_METHODS_SIGNAL_LEVEL_LINES: tuple[str, ...] = _signal_level_order_methods(ORDER_METHODS_LINES)

ORDER_METHODS_REVERSE_SIGNAL_LEVEL_LINES: tuple[str, ...] = _signal_level_order_methods(
    _swap_once(
        _swap_once(
            _swap_once(
                ORDER_METHODS_REVERSE_LINES,
                "    self._intent = ReversalIntent(\n"
                "        new_side, qty, exit_order.client_order_id, pos.id, int(bar.ts_init)\n"
                "    )\n",
                "    self._intent = ReversalIntent(\n"
                "        new_side, qty, exit_order.client_order_id, pos.id, int(bar.ts_init), self._pending_levels\n"
                "    )\n"
                "    self._pending_levels = None  # the intent owns the new side's levels now\n",
            ),
            "    self._bars_in_trade = 0\n    self.submit_order(\n",
            "    self._bars_in_trade = 0\n    self._pending_levels = intent.levels\n    self.submit_order(\n",
        ),
        "    if pos is None:\n        return\n    self._drop_queued_protection()\n    for order in self._protective_orders():\n"
        "        self._send_command(self.cancel_order, order)\n    exit_order",
        "    if pos is None:\n        self._pending_levels = None  # nothing to reverse: the sized entry is dropped\n        return\n"
        "    self._drop_queued_protection()\n    for order in self._protective_orders():\n"
        "        self._send_command(self.cancel_order, order)\n    exit_order",
    )
)


def _signal_level_event(lines: tuple[str, ...]) -> tuple[str, ...]:
    """PositionOpened hands the pending snapshot to the position; PositionClosed releases it."""
    lines = _swap_once(
        lines,
        "            self._sync_position_state()\n            # Submit SL/TP using actual fill price",
        "            self._sync_position_state()\n"
        "            self._levels, self._pending_levels = self._pending_levels, None\n"
        "            # Submit SL/TP using actual fill price",
    )
    return _swap_once(
        lines,
        "            self._trailing_best_sl = None\n",
        "            self._trailing_best_sl = None\n            self._levels = None\n",
    )


ON_EVENT_SIGNAL_LEVEL_LINES: tuple[str, ...] = _signal_level_event(ON_EVENT_LINES)
ON_EVENT_REVERSE_SIGNAL_LEVEL_LINES: tuple[str, ...] = _signal_level_event(ON_EVENT_REVERSE_LINES)

_RESET_SIGNAL_LEVEL = ("    self._levels = None", "    self._pending_levels = None")
ON_RESET_SIGNAL_LEVEL_LINES: tuple[str, ...] = (*ON_RESET_LINES, *_RESET_SIGNAL_LEVEL)
ON_RESET_REVERSE_SIGNAL_LEVEL_LINES: tuple[str, ...] = (
    *ON_RESET_REVERSE_LINES,
    *_RESET_SIGNAL_LEVEL,
)
