/**
 * Tests for the backtest launch body (vibe-quant-2gyk1.2, S7a).
 *
 * A default form must produce exactly the body the form built inline before
 * sizing existed: no sizing keys in `parameters`.
 */
import { describe, expect, it } from "vitest";
import {
  type BacktestLaunchForm,
  buildBacktestLaunchBody,
} from "@/components/backtest/backtestLaunchBody";
import {
  DEFAULT_ATR_MULTIPLIER,
  DEFAULT_ATR_PERIOD,
  DEFAULT_MAX_POSITION_PCT,
  DEFAULT_RISK_PCT,
} from "@/lib/sizing";

function defaultForm(overrides: Partial<BacktestLaunchForm> = {}): BacktestLaunchForm {
  return {
    strategyId: 7,
    symbols: ["BTCUSDT"],
    timeframe: "1m",
    startDate: "2025-01-01",
    endDate: "2025-04-01",
    initialBalance: 10000,
    leverage: 10,
    maxPositionPct: DEFAULT_MAX_POSITION_PCT,
    riskPct: DEFAULT_RISK_PCT,
    // ATR sizing (vibe-quant-hrhok AC2): risk mode sends nothing, ATR sends three keys.
    sizingMode: "risk",
    atrPeriod: DEFAULT_ATR_PERIOD,
    atrMultiplier: DEFAULT_ATR_MULTIPLIER,
    // Margin limit (T6): "" is the empty field = OFF.
    maxMarginPct: "",
    liquidationMode: "off",
    sweep: null,
    mode: "screening",
    latencyPreset: "",
    bnbDiscount: true,
    entryOrder: "market",
    makerOffsetTicks: 1,
    makerEntryTimeoutBars: 3,
    ...overrides,
  };
}

describe("buildBacktestLaunchBody", () => {
  it("equals the pre-sizing literal for a default form (no sizing keys)", () => {
    expect(buildBacktestLaunchBody(defaultForm())).toStrictEqual({
      strategy_id: 7,
      symbols: ["BTCUSDT"],
      timeframe: "1m",
      start_date: "2025-01-01",
      end_date: "2025-04-01",
      parameters: { initial_balance: 10000, leverage: 10 },
    });
  });

  it("stores max_position_pct 1 and risk_per_trade 0.01 for exposure 1 / risk 1%", () => {
    const body = buildBacktestLaunchBody(defaultForm({ maxPositionPct: 1, riskPct: 1 }));
    expect(body.parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
      max_position_pct: 1,
      risk_per_trade: 0.01,
    });
  });

  it("stores no keys for an explicit 0.5 / 2% and only the moved key otherwise", () => {
    expect(
      buildBacktestLaunchBody(defaultForm({ maxPositionPct: 0.5, riskPct: 2 })).parameters,
    ).toStrictEqual({ initial_balance: 10000, leverage: 10 });
    expect(buildBacktestLaunchBody(defaultForm({ riskPct: 7 })).parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
      risk_per_trade: 0.07,
    });
  });

  it("keeps sizing next to the sweep and the validation extras", () => {
    const body = buildBacktestLaunchBody(
      defaultForm({
        maxPositionPct: 2,
        sweep: { rsi_period: [10, 14] },
        mode: "validation",
        latencyPreset: "__none__",
        bnbDiscount: false,
        entryOrder: "post_only",
        liquidationMode: "isolated",
      }),
    );
    expect(body.parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
      max_position_pct: 2,
      sweep: { rsi_period: [10, 14] },
    });
    expect(body.latency_preset).toBeNull();
    expect(body.bnb_discount).toBe(false);
    expect(body.entry_order).toBe("post_only");
    expect(body.liquidation_mode).toBe("isolated");
  });

  it("omits bnb_discount for a screening run when the discount is checked (the default)", () => {
    const body = buildBacktestLaunchBody(defaultForm({ mode: "screening", bnbDiscount: true }));
    expect(body).not.toHaveProperty("bnb_discount");
  });

  it("sends bnb_discount: false for a screening run when the discount is unchecked", () => {
    const body = buildBacktestLaunchBody(defaultForm({ mode: "screening", bnbDiscount: false }));
    expect(body.bnb_discount).toBe(false);
  });

  it("sends bnb_discount: false for a validation run when the discount is unchecked", () => {
    const body = buildBacktestLaunchBody(defaultForm({ mode: "validation", bnbDiscount: false }));
    expect(body.bnb_discount).toBe(false);
  });

  it("omits bnb_discount for a validation run when the discount is checked (the default)", () => {
    const body = buildBacktestLaunchBody(defaultForm({ mode: "validation", bnbDiscount: true }));
    expect(body).not.toHaveProperty("bnb_discount");
  });
});

/**
 * T6 (bead vibe-quant-t8nrv): the margin limit rides in `parameters`, and only when
 * the field holds a value — an empty field leaves the run's numbers as today.
 */
describe("buildBacktestLaunchBody margin limit", () => {
  it("sends no max_margin_pct for an empty field", () => {
    expect(buildBacktestLaunchBody(defaultForm({ maxMarginPct: "" })).parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
    });
  });

  it("stores max_margin_pct 0.5 for a limit of 50% of equity", () => {
    expect(buildBacktestLaunchBody(defaultForm({ maxMarginPct: "50" })).parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
      max_margin_pct: 0.5,
    });
  });

  it("stores the inclusive 100% edge as 1, next to the other parameters", () => {
    const body = buildBacktestLaunchBody(
      defaultForm({ maxMarginPct: "100", mode: "validation", bnbDiscount: false }),
    );
    expect(body.parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
      max_margin_pct: 1,
    });
    expect(body.bnb_discount).toBe(false);
  });
});

/**
 * ATR sizing (bead vibe-quant-hrhok AC2): the backtest launch carries the three
 * `parameters.sizing_*` keys in ATR mode only. Risk mode stores nothing new, so its
 * body is byte-identical to the pre-ATR one whatever the hidden ATR fields hold.
 */
describe("buildBacktestLaunchBody ATR sizing", () => {
  it("sends no ATR keys in risk mode, whatever the fields hold", () => {
    for (const atr of [
      { atrPeriod: 14 as const, atrMultiplier: 2 as const },
      { atrPeriod: 20 as const, atrMultiplier: 1.5 as const },
      { atrPeriod: "" as const, atrMultiplier: "" as const },
      { atrPeriod: 0 as const, atrMultiplier: -1 as const },
    ]) {
      expect(
        buildBacktestLaunchBody(defaultForm({ sizingMode: "risk", ...atr })).parameters,
      ).toStrictEqual({ initial_balance: 10000, leverage: 10 });
    }
  });

  it("stores all three ATR keys, defaults included", () => {
    const body = buildBacktestLaunchBody(defaultForm({ sizingMode: "atr" }));
    expect(body.parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
      sizing_mode: "atr",
      sizing_atr_period: 14,
      sizing_atr_multiplier: 2,
    });
  });

  it("stores a moved period and multiplier next to cap and risk", () => {
    const body = buildBacktestLaunchBody(
      defaultForm({
        sizingMode: "atr",
        atrPeriod: 20,
        atrMultiplier: 1.5,
        maxPositionPct: 1,
        riskPct: 1,
      }),
    );
    expect(body.parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
      max_position_pct: 1,
      risk_per_trade: 0.01,
      sizing_mode: "atr",
      sizing_atr_period: 20,
      sizing_atr_multiplier: 1.5,
    });
  });

  it("keeps the ATR keys beside the sweep and the validation extras", () => {
    const body = buildBacktestLaunchBody(
      defaultForm({ sizingMode: "atr", sweep: { rsi_period: [10, 14] }, mode: "validation" }),
    );
    expect(body.parameters).toStrictEqual({
      initial_balance: 10000,
      leverage: 10,
      sizing_mode: "atr",
      sizing_atr_period: 14,
      sizing_atr_multiplier: 2,
      sweep: { rsi_period: [10, 14] },
    });
  });
});
