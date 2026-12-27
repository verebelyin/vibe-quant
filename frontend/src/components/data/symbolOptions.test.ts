import { describe, expect, it } from "vitest";
import { buildSymbolOptions } from "@/components/data/symbolOptions";

describe("buildSymbolOptions", () => {
  it("offers a supported coin with no archived data (the whole point)", () => {
    const options = buildSymbolOptions(["BTCUSDT", "HYPEUSDT"], ["BTCUSDT"]);
    expect(options).toEqual([
      { symbol: "BTCUSDT", hasData: true },
      { symbol: "HYPEUSDT", hasData: false },
    ]);
  });

  it("keeps supported order and then appends archive-only extras", () => {
    const options = buildSymbolOptions(["SOLUSDT", "BTCUSDT"], ["DOGEUSDT", "BTCUSDT"]);
    expect(options.map((o) => o.symbol)).toEqual(["SOLUSDT", "BTCUSDT", "DOGEUSDT"]);
  });

  it("lists a symbol present in both sources exactly once, marked as archived", () => {
    const options = buildSymbolOptions(["ETHUSDT"], ["ETHUSDT", "ETHUSDT"]);
    expect(options).toEqual([{ symbol: "ETHUSDT", hasData: true }]);
  });

  it("still lists archived symbols when the supported list is empty", () => {
    const options = buildSymbolOptions([], ["BTCUSDT"]);
    expect(options).toEqual([{ symbol: "BTCUSDT", hasData: true }]);
  });

  it("returns nothing for two empty sources", () => {
    expect(buildSymbolOptions([], [])).toEqual([]);
  });
});
