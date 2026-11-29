import { useEffect, useState } from "react";
import { toast } from "sonner";
import {
  getListDiscoveryJobsApiDiscoveryJobsGetQueryKey,
  useFullHistoryStartApiDiscoveryFullHistoryStartGet,
  useGetIndicatorPoolApiDiscoveryIndicatorPoolGet,
  useLaunchDiscoveryApiDiscoveryLaunchPost,
  useListDiscoveryJobsApiDiscoveryJobsGet,
} from "@/api/generated/discovery/discovery";
import { queryClient } from "@/api/query-client";
import { parseMaxMarginPct } from "@/components/backtest/marginLimit";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { DatasetRangeIndicator } from "@/components/ui/DatasetRangeIndicator";
import { DatePicker } from "@/components/ui/date-picker";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useDatasetDateRange } from "@/hooks/useDatasetDateRange";
import {
  DEFAULT_LEVERAGE,
  LIQUIDATION_MODE_OPTIONS,
  type LiquidationMode,
  MAX_LEVERAGE,
  MIN_LEVERAGE,
} from "@/lib/liquidation";
import { fmtSharpe } from "@/lib/metrics";
import {
  atrSizingProblems,
  DEFAULT_ATR_MULTIPLIER,
  DEFAULT_ATR_PERIOD,
  DEFAULT_MAX_POSITION_PCT,
  DEFAULT_RISK_PCT,
  MAX_ATR_MULTIPLIER,
  MAX_ATR_PERIOD,
  MAX_MAX_POSITION_PCT,
  MAX_RISK_PCT,
  MIN_ATR_PERIOD,
  type SizingMode,
  sizingProblems,
} from "@/lib/sizing";
import { formatApiErrorDetail } from "./apiErrorDetail";
import {
  budgetFor,
  budgetOnTimeframeChange,
  dangerAdvice,
  discoveryEvalEstimate,
  EVAL_CORES,
  evalBudget,
  gridSetupCount,
  secPerEvalFor,
} from "./discoveryEstimate";
import {
  BANKROLL_GRID_MODES,
  type BankrollGridForm,
  type BankrollGridMode,
  buildDiscoveryLaunchBody,
  crossWindowMinSharpeProblem,
  type DiscoveryExitGenes,
  type DiscoverySymbolAgg,
  gridCrossCheckLeverage,
  MAX_BANKROLL_CELLS,
  parseBankrollGrid,
  parseCrossWindowMonths,
  symbolAggProblems,
} from "./discoveryLaunchBody";
import { fullHistoryParams, usePowerPreflight } from "./usePowerPreflight";

export interface DiscoveryConvergenceConfig {
  convergenceWindow: number;
  convergenceThreshold: number;
}

interface DiscoveryConfigProps {
  onConvergenceChange?: (config: DiscoveryConvergenceConfig) => void;
}

/** The form opens on 4h, whose P-2 budget is 50x20 with convergence 10 (vibe-quant-wnqea). */
const INITIAL_TIMEFRAME = "4h";
const INITIAL_BUDGET = budgetFor(INITIAL_TIMEFRAME);

export function DiscoveryConfig({ onConvergenceChange }: DiscoveryConfigProps) {
  // GA parameters (sensible defaults for quick exploration)
  const [population, setPopulation] = useState(INITIAL_BUDGET.population);
  const [generations, setGenerations] = useState(INITIAL_BUDGET.generations);
  const [crossoverRate, setCrossoverRate] = useState(0.8);
  const [mutationRate, setMutationRate] = useState(0.1);
  const [eliteCount, setEliteCount] = useState(2);
  const [tournamentSize, setTournamentSize] = useState(3);
  const [convergenceWindow, setConvergenceWindow] = useState(INITIAL_BUDGET.convergenceWindow);
  const [convergenceThreshold, setConvergenceThreshold] = useState(0.001);

  // Target config
  const [symbols, setSymbols] = useState("BTCUSDT");
  const [timeframe, setTimeframe] = useState(INITIAL_TIMEFRAME);
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");

  // Indicator pool
  const [selectedIndicators, setSelectedIndicators] = useState<string[]>([]);

  // Overfitting & robustness knobs (match DiscoveryLaunchRequest defaults)
  const [robustnessOpen, setRobustnessOpen] = useState(false);
  const [direction, setDirection] = useState<"long" | "short" | "both" | "random">("random");
  const [evalWindows, setEvalWindows] = useState(3);
  // Default 0.8 = last 20% of the range is a holdout used once as the final
  // pass/fail gate (vibe-quant-e70tl.5). 0 explicitly disables it.
  const [trainTestSplit, setTrainTestSplit] = useState(0.8);
  const [numSeeds, setNumSeeds] = useState(1);
  const [symbolAgg, setSymbolAgg] = useState<DiscoverySymbolAgg>("portfolio");
  const [exitGenes, setExitGenes] = useState<DiscoveryExitGenes>("fixed");
  const [wfaOosStepDays, setWfaOosStepDays] = useState(0);
  const [wfaMinConsistency, setWfaMinConsistency] = useState(0.75);
  const [crossWindowMonths, setCrossWindowMonths] = useState("");
  // "" = empty field: the stored default (0.5, shown 0.60) applies and no key is
  // sent. String state so an unparseable entry shows an inline error (R39b).
  const [crossWindowMinSharpe, setCrossWindowMinSharpe] = useState("");
  const [crossWindowMinSharpeUnreadable, setCrossWindowMinSharpeUnreadable] = useState(false);

  // Diversity knobs (E4)
  const [immigrantFraction, setImmigrantFraction] = useState(0.15);
  const [entropyThreshold, setEntropyThreshold] = useState(0.4);
  const [crowdingEnabled, setCrowdingEnabled] = useState(true);

  // Warm-start (E5)
  const [seedRunId, setSeedRunId] = useState<string>("");
  const [rngSeed, setRngSeed] = useState<string>("");

  // Bootstrap CI gate (bd-l8ka): low-budget regimes (4h/pop=12/gens=8) rarely
  // reach the 100-trade threshold; operators bypass via these footgun flags.
  const [noBootstrapCi, setNoBootstrapCi] = useState(false);
  const [bootstrapMinSharpe, setBootstrapMinSharpe] = useState<string>("");

  // Fee schedule (bd vibe-quant-ugazp): the BNB discount is the default (the user
  // pays fees in BNB); unchecking sends the opt-out.
  const [bnbDiscount, setBnbDiscount] = useState(true);

  // Liquidation / leverage (vibe-quant-6wq6w): one leverage value (whole
  // number 1-125, default 10) is honoured in every mode; a default run sends
  // neither key.
  const [liquidationMode, setLiquidationMode] = useState<LiquidationMode>("off");
  const [leverage, setLeverage] = useState(DEFAULT_LEVERAGE);
  // Sizing (vibe-quant-2gyk1.2): "" = an empty field, which is a problem.
  const [maxPos, setMaxPos] = useState<number | "">(DEFAULT_MAX_POSITION_PCT);
  const [riskPct, setRiskPct] = useState<number | "">(DEFAULT_RISK_PCT);
  // ATR sizing (vibe-quant-hrhok AC2): risk by default; the ATR inputs show only in
  // ATR mode and a risk run sends nothing new.
  const [sizingMode, setSizingMode] = useState<SizingMode>("risk");
  const [atrPeriod, setAtrPeriod] = useState<number | "">(DEFAULT_ATR_PERIOD);
  const [atrMultiplier, setAtrMultiplier] = useState<number | "">(DEFAULT_ATR_MULTIPLIER);
  // Margin limit (T6, vibe-quant-t8nrv): a percent of equity, "" = no limit at all.
  const [maxMarginPct, setMaxMarginPct] = useState<string>("");
  // Bankroll grid (T8/T9, vibe-quant-t8nrv): opt-in; searches margin mode x leverage x
  // cushion and is EXCLUSIVE with the run-level Liquidation/Leverage/Max margin fields.
  const [bankrollGridEnabled, setBankrollGridEnabled] = useState(false);
  const [bankrollModes, setBankrollModes] = useState<BankrollGridMode[]>(["isolated", "cross"]);
  const [bankrollLeverages, setBankrollLeverages] = useState("5, 10");
  const [bankrollMaxMarginPcts, setBankrollMaxMarginPcts] = useState("25, 50");
  const bankrollGridForm: BankrollGridForm = {
    enabled: bankrollGridEnabled,
    modes: bankrollModes,
    leverages: bankrollLeverages,
    maxMarginPcts: bankrollMaxMarginPcts,
  };
  const bankrollGrid = parseBankrollGrid(bankrollGridForm);

  // The margin limit (T6) is optional — an empty field means OFF — but a value outside
  // (0, 100] is refused here, before the launch.
  const marginLimit = parseMaxMarginPct(maxMarginPct);
  // A grid checks the exposure cap at EVERY cell, so the run-level leverage cross-check uses
  // the smallest grid leverage (the binding one); an invalid grid is named instead.
  const crossCheckLeverage = gridCrossCheckLeverage(bankrollGrid, leverage);
  const parsedCrossWindowMonths = parseCrossWindowMonths(crossWindowMonths);
  // The typed cross-window min Sharpe is in √365 units; garbage blocks the launch
  // instead of being dropped (R39b/C15-2). With no offsets the field is disabled and
  // not sent, so it cannot block.
  const crossWindowMinSharpeIssue =
    parsedCrossWindowMonths.length === 0
      ? null
      : crossWindowMinSharpeUnreadable
        ? "Min Sharpe (ann √365) must be a number"
        : crossWindowMinSharpeProblem(crossWindowMinSharpe);
  const sizingIssues = [
    ...sizingProblems(maxPos, riskPct, crossCheckLeverage),
    ...(marginLimit.kind === "invalid" ? [marginLimit.message] : []),
    ...(bankrollGrid.kind === "invalid" ? [bankrollGrid.message] : []),
    // ATR inputs are validated only in ATR mode, so risk mode never reports a
    // problem for a field it does not show.
    ...(sizingMode === "atr" ? atrSizingProblems(atrPeriod, atrMultiplier) : []),
  ];

  const symbolCount = symbols.split(",").filter((s) => s.trim() !== "").length;
  // Pooled needs 2+ coins and the NT evaluator (the launch sends no evaluator key, so the
  // effective one is the API default "nt"); the form refuses with the API's own texts.
  const symbolAggIssues = symbolAggProblems(
    symbols
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
    symbolAgg,
  );

  const indicatorPoolQuery = useGetIndicatorPoolApiDiscoveryIndicatorPoolGet();
  const launchMutation = useLaunchDiscoveryApiDiscoveryLaunchPost();
  const datasetRange = useDatasetDateRange();
  const jobsQuery = useListDiscoveryJobsApiDiscoveryJobsGet();

  const completedJobs = (() => {
    const resp = jobsQuery.data;
    if (!resp || resp.status !== 200) return [];
    return resp.data
      .filter(
        // Runs without persisted champions have nothing to seed from — the
        // pipeline would silently fall back to a random population.
        (j) => j.status === "completed" && (j.strategies_found ?? 0) > 0,
      )
      .sort((a, b) => (b.run_id ?? 0) - (a.run_id ?? 0));
  })();

  const selectedSeedJob = completedJobs.find((j) => String(j.run_id) === seedRunId);

  // Auto-populate dates: default to last 3 months of available data
  useEffect(() => {
    if (!endDate && datasetRange.maxEnd) setEndDate(datasetRange.maxEnd);
    if (!startDate && datasetRange.maxEnd) {
      // 3 months before dataset end (not full range — avoids 4x runtime on 1m)
      const end = new Date(datasetRange.maxEnd);
      end.setMonth(end.getMonth() - 3);
      const threeMonthsBack = end.toISOString().slice(0, 10);
      // Use whichever is later: 3mo back or dataset start
      const bounded =
        datasetRange.minStart && threeMonthsBack < datasetRange.minStart
          ? datasetRange.minStart
          : threeMonthsBack;
      setStartDate(bounded);
    }
  }, [datasetRange.minStart, datasetRange.maxEnd]); // eslint-disable-line react-hooks/exhaustive-deps

  const indicators: Array<{ name: string; [key: string]: unknown }> =
    indicatorPoolQuery.data?.status === 200
      ? (indicatorPoolQuery.data.data as Array<{ name: string; [key: string]: unknown }>)
      : [];

  const indicatorNames = indicators.map((i) => String(i.name ?? i));

  function handleToggleIndicator(name: string) {
    setSelectedIndicators((prev) =>
      prev.includes(name) ? prev.filter((n) => n !== name) : [...prev, name],
    );
  }

  function handleSelectAll() {
    setSelectedIndicators(
      selectedIndicators.length === indicatorNames.length ? [] : [...indicatorNames],
    );
  }

  // Switching timeframe adopts the new timeframe's budget, unless the user edited the
  // current one (P-2: 4h -> 50x20/convergence 10, everything else 20x15/5).
  function handleTimeframeChange(next: string) {
    const budget = budgetOnTimeframeChange(timeframe, next, {
      population,
      generations,
      convergenceWindow,
    });
    setPopulation(budget.population);
    setGenerations(budget.generations);
    if (budget.convergenceWindow !== convergenceWindow) {
      setConvergenceWindow(budget.convergenceWindow);
      onConvergenceChange?.({ convergenceWindow: budget.convergenceWindow, convergenceThreshold });
    }
    setTimeframe(next);
  }

  const symbolList = symbols
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  // The body the launch sends; the power preflight asks about exactly this body.
  const launchBody =
    maxPos === "" || riskPct === ""
      ? null
      : buildDiscoveryLaunchBody({
          population,
          generations,
          mutationRate,
          crossoverRate,
          eliteCount,
          tournamentSize,
          convergenceWindow,
          symbols,
          timeframe,
          startDate,
          endDate,
          direction,
          evalWindows,
          trainTestSplit,
          numSeeds,
          symbolAgg,
          exitGenes,
          wfaOosStepDays,
          wfaMinConsistency,
          crossWindowMonths,
          crossWindowMinSharpe,
          immigrantFraction,
          entropyThreshold,
          crowdingEnabled,
          seedRunId,
          rngSeed,
          noBootstrapCi,
          bootstrapMinSharpe,
          bnbDiscount,
          liquidationMode,
          leverage,
          maxPositionPct: maxPos,
          riskPct,
          sizingMode,
          atrPeriod,
          atrMultiplier,
          maxMarginPct,
          bankrollGrid: bankrollGridForm,
          selectedIndicators,
        });
  const preflight = usePowerPreflight(
    launchBody !== null && symbolList.length > 0 && startDate && endDate ? launchBody : null,
  );
  // "Use full history" (clamped to MARK coverage when liquidation is on): asked by symbol
  // set + MARK need only, so a range the preflight refuses can still be widened.
  const historyParams = fullHistoryParams(launchBody);
  const fullHistory = useFullHistoryStartApiDiscoveryFullHistoryStartGet(
    historyParams ?? { symbols: "" },
    { query: { enabled: historyParams !== null, retry: false } },
  );
  const fullHistoryStart =
    historyParams !== null && fullHistory.data?.status === 200
      ? fullHistory.data.data.full_history_start
      : null;

  function handleLaunch() {
    if (symbolList.length === 0) {
      toast.error("Enter at least one symbol");
      return;
    }
    if (maxPos === "" || riskPct === "" || sizingIssues.length > 0) return;
    if (symbolAggIssues.length > 0) return;
    if (crossWindowMinSharpeIssue !== null) return;
    if (eliteCount >= population) {
      toast.error("Elite count must be less than population size");
      return;
    }

    if (rngSeed.trim() !== "" && !Number.isInteger(Number(rngSeed))) {
      toast.error("Seed must be an integer");
      return;
    }

    if (launchBody === null) return;
    launchMutation.mutate(
      {
        data: launchBody,
      },
      {
        onSuccess: (resp) => {
          if (resp.status === 201) {
            toast.success("Discovery launched", {
              description: `Run ID: ${resp.data.run_id}`,
            });
            queryClient.invalidateQueries({
              queryKey: getListDiscoveryJobsApiDiscoveryJobsGetQueryKey(),
            });
          }
        },
        onError: (err: unknown) => {
          let message = "Launch failed";
          if (err instanceof Error) {
            message = err.message;
          }
          // The API client throws an ApiError carrying FastAPI's parsed body;
          // prefer its `detail` (string or pydantic list) over the status line.
          const detail = formatApiErrorDetail(err);
          if (detail) {
            message = detail;
          }
          toast.error("Discovery launch failed", {
            description: message,
            duration: 8000,
          });
        },
      },
    );
  }

  return (
    <div className="space-y-6">
      {/* GA Parameters */}
      <div className="space-y-4 rounded-lg border border-border bg-card p-4">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-foreground">
          GA Parameters
        </h3>
        <div className="grid grid-cols-2 gap-4 md:grid-cols-3">
          <div className="space-y-2">
            <Label htmlFor="population">Population Size</Label>
            <Input
              id="population"
              type="number"
              min={10}
              value={population}
              onChange={(e) => setPopulation(Number(e.target.value))}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="generations">Generations</Label>
            <Input
              id="generations"
              type="number"
              min={1}
              value={generations}
              onChange={(e) => setGenerations(Number(e.target.value))}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="crossover-rate">Crossover Rate</Label>
            <Input
              id="crossover-rate"
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={crossoverRate}
              onChange={(e) => setCrossoverRate(Number(e.target.value))}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="mutation-rate">Mutation Rate</Label>
            <Input
              id="mutation-rate"
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={mutationRate}
              onChange={(e) => setMutationRate(Number(e.target.value))}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="elite-count">Elite Count</Label>
            <Input
              id="elite-count"
              type="number"
              min={0}
              value={eliteCount}
              onChange={(e) => setEliteCount(Number(e.target.value))}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="tournament-size">Tournament Size</Label>
            <Input
              id="tournament-size"
              type="number"
              min={2}
              value={tournamentSize}
              onChange={(e) => setTournamentSize(Number(e.target.value))}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="convergence-window">Convergence Window</Label>
            <Input
              id="convergence-window"
              type="number"
              min={2}
              max={50}
              value={convergenceWindow}
              onChange={(e) => {
                const v = Number(e.target.value);
                setConvergenceWindow(v);
                onConvergenceChange?.({ convergenceWindow: v, convergenceThreshold });
              }}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="convergence-threshold">Convergence Threshold</Label>
            <Input
              id="convergence-threshold"
              type="number"
              min={0}
              max={1}
              step={0.0001}
              value={convergenceThreshold}
              onChange={(e) => {
                const v = Number(e.target.value);
                setConvergenceThreshold(v);
                onConvergenceChange?.({ convergenceWindow, convergenceThreshold: v });
              }}
            />
          </div>
        </div>
      </div>

      {/* Indicator Pool */}
      <div className="space-y-4 rounded-lg border border-border bg-card p-4">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-foreground">
            Indicator Pool
          </h3>
          <div className="flex items-center gap-2">
            <Badge variant="outline" className="text-xs">
              {selectedIndicators.length}/{indicatorNames.length}
            </Badge>
            <Button
              type="button"
              variant="link"
              size="xs"
              onClick={handleSelectAll}
              disabled={indicatorNames.length === 0}
            >
              {selectedIndicators.length === indicatorNames.length ? "Deselect All" : "Select All"}
            </Button>
          </div>
        </div>

        {indicatorPoolQuery.isLoading && (
          <p className="text-xs text-muted-foreground">Loading indicators...</p>
        )}
        {indicatorNames.length === 0 && !indicatorPoolQuery.isLoading && (
          <p className="text-xs italic text-muted-foreground">No indicators available.</p>
        )}

        <div className="max-h-48 overflow-y-auto rounded-md border border-border bg-input p-2 dark:bg-input/30">
          {indicatorNames.map((name) => (
            <div
              key={name}
              className="flex cursor-pointer items-center gap-2 rounded px-2 py-1 text-sm text-foreground transition-colors hover:opacity-80"
            >
              <Checkbox
                id={`ind-${name}`}
                checked={selectedIndicators.includes(name)}
                onCheckedChange={() => handleToggleIndicator(name)}
              />
              <Label htmlFor={`ind-${name}`} className="cursor-pointer font-mono text-xs">
                {name}
              </Label>
            </div>
          ))}
        </div>
      </div>

      {/* Target Config */}
      <div className="space-y-4 rounded-lg border border-border bg-card p-4">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-foreground">
          Target Config
        </h3>
        <div className="grid grid-cols-2 gap-4">
          <div className="space-y-2">
            <Label htmlFor="symbols">Symbols (comma-separated)</Label>
            <Input
              id="symbols"
              value={symbols}
              onChange={(e) => setSymbols(e.target.value)}
              placeholder="BTCUSDT, ETHUSDT"
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="disc-timeframe">Timeframe</Label>
            <Select value={timeframe} onValueChange={handleTimeframeChange}>
              <SelectTrigger id="disc-timeframe" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="1s">1 second (sub-bar data required)</SelectItem>
                <SelectItem value="5s">5 seconds (sub-bar data required)</SelectItem>
                <SelectItem value="1m">1 minute</SelectItem>
                <SelectItem value="5m">5 minutes</SelectItem>
                <SelectItem value="15m">15 minutes</SelectItem>
                <SelectItem value="1h">1 hour</SelectItem>
                <SelectItem value="4h">4 hours</SelectItem>
                <SelectItem value="1d">1 day</SelectItem>
              </SelectContent>
            </Select>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Label>Date Range</Label>
          <DatasetRangeIndicator
            items={datasetRange.items}
            minStart={datasetRange.minStart}
            maxEnd={datasetRange.maxEnd}
            isLoading={datasetRange.isLoading}
            onApply={(start, end) => {
              setStartDate(start);
              setEndDate(end);
            }}
          />
        </div>
        <div className="grid grid-cols-2 gap-4">
          <div className="space-y-2">
            <Label htmlFor="disc-start-date" className="text-xs text-muted-foreground">
              Start
            </Label>
            <DatePicker
              id="disc-start-date"
              value={startDate}
              onChange={setStartDate}
              placeholder="Start date"
            />
            <Button
              type="button"
              variant="link"
              size="xs"
              className="h-auto px-0"
              disabled={fullHistoryStart === null}
              onClick={() => fullHistoryStart && setStartDate(fullHistoryStart)}
              title="Start at the latest first full day of 1m data among the selected symbols (MARK coverage when liquidation is on)"
            >
              Use full history{fullHistoryStart ? ` (${fullHistoryStart})` : ""}
            </Button>
          </div>
          <div className="space-y-2">
            <Label htmlFor="disc-end-date" className="text-xs text-muted-foreground">
              End
            </Label>
            <DatePicker
              id="disc-end-date"
              value={endDate}
              onChange={setEndDate}
              placeholder="End date"
            />
          </div>
        </div>
        {/* Power preflight (vibe-quant-clmmc.1): reporting only, never blocks a launch. */}
        <div className="space-y-1 text-xs" data-testid="discovery-power">
          {preflight.kind === "ok" && (
            <p className="text-muted-foreground">{preflight.data.line}</p>
          )}
          {preflight.kind === "ok" && preflight.data.warning && (
            <p className="text-amber-600 dark:text-amber-400">{preflight.data.warning}</p>
          )}
          {preflight.kind === "error" && (
            <p className="text-muted-foreground">Power: {preflight.message}</p>
          )}
        </div>
        {/* Fee schedule (bd vibe-quant-2gyk1.4): BNB-discounted rates */}
        <div className="flex items-center gap-2">
          <Checkbox
            id="disc-bnb-discount"
            checked={bnbDiscount}
            onCheckedChange={(v) => setBnbDiscount(v === true)}
          />
          <Label htmlFor="disc-bnb-discount" className="cursor-pointer text-xs">
            Pay fees in BNB (−10%)
          </Label>
        </div>
        {/* Liquidation + leverage (vibe-quant-6wq6w): the venue runs at the
            value in every mode, so the input is always visible. */}
        <div className="grid grid-cols-2 gap-4">
          <div className="space-y-2">
            <Label htmlFor="disc-liquidation-mode">Liquidation</Label>
            <Select
              value={liquidationMode}
              onValueChange={(v) => setLiquidationMode(v as LiquidationMode)}
              disabled={bankrollGridEnabled}
            >
              <SelectTrigger id="disc-liquidation-mode" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {LIQUIDATION_MODE_OPTIONS.map((o) => (
                  <SelectItem key={o.value} value={o.value}>
                    {o.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="space-y-2">
            <Label htmlFor="disc-leverage">Leverage (1-125)</Label>
            <Input
              id="disc-leverage"
              type="number"
              min={MIN_LEVERAGE}
              max={MAX_LEVERAGE}
              step={1}
              value={leverage}
              onChange={(e) => setLeverage(Number(e.target.value))}
              disabled={bankrollGridEnabled}
            />
            <p className="text-xs text-muted-foreground">
              Venue leverage; changes results only with Liquidation on.
            </p>
          </div>
          <div className="space-y-2">
            <Label htmlFor="disc-sizing-mode">Sizing mode</Label>
            <Select value={sizingMode} onValueChange={(v) => setSizingMode(v as SizingMode)}>
              <SelectTrigger id="disc-sizing-mode" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="risk">Risk (strategy stop distance)</SelectItem>
                <SelectItem value="atr">ATR (volatility)</SelectItem>
              </SelectContent>
            </Select>
            <p className="text-xs text-muted-foreground">
              What the risk budget divides by: the strategy's own stop distance, or ATR(period) ×
              multiplier on the strategy timeframe.
            </p>
          </div>
          <div className="space-y-2">
            <Label htmlFor="disc-max-exposure">Max exposure (× balance)</Label>
            <Input
              id="disc-max-exposure"
              type="number"
              min={0}
              max={MAX_MAX_POSITION_PCT}
              step="any"
              value={maxPos}
              onChange={(e) => setMaxPos(e.target.value === "" ? "" : Number(e.target.value))}
            />
            <p className="text-xs text-muted-foreground">
              Largest position per symbol, as a multiple of your account (0.5 = half the account).
              Must not exceed leverage.
              {symbolCount > 1 &&
                ` Applies per symbol: ${symbolCount} symbols can hold up to ${symbolCount} × this in total.`}
            </p>
          </div>
          <div className="space-y-2">
            <Label htmlFor="disc-risk-per-trade">Risk per trade (%)</Label>
            <Input
              id="disc-risk-per-trade"
              type="number"
              min={0}
              max={MAX_RISK_PCT}
              step="any"
              value={riskPct}
              onChange={(e) => setRiskPct(e.target.value === "" ? "" : Number(e.target.value))}
            />
            <p className="text-xs text-muted-foreground">
              How much of the account one stopped-out trade may lose (2 = 2%).
            </p>
          </div>
          {sizingMode === "atr" && (
            <>
              <div className="space-y-2">
                <Label htmlFor="disc-atr-period">ATR period (bars)</Label>
                <Input
                  id="disc-atr-period"
                  type="number"
                  min={MIN_ATR_PERIOD}
                  max={MAX_ATR_PERIOD}
                  step={1}
                  value={atrPeriod}
                  onChange={(e) =>
                    setAtrPeriod(e.target.value === "" ? "" : Number(e.target.value))
                  }
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="disc-atr-multiplier">ATR multiplier</Label>
                <Input
                  id="disc-atr-multiplier"
                  type="number"
                  min={0}
                  max={MAX_ATR_MULTIPLIER}
                  step="any"
                  value={atrMultiplier}
                  onChange={(e) =>
                    setAtrMultiplier(e.target.value === "" ? "" : Number(e.target.value))
                  }
                />
                <p className="text-xs text-muted-foreground">
                  The stop distance is ATR(period) × multiplier; ATR sizing shrinks a position when
                  the market gets volatile.
                </p>
              </div>
            </>
          )}
          <div className="space-y-2">
            <Label htmlFor="disc-max-margin-pct">Max margin in use (% of equity)</Label>
            <Input
              id="disc-max-margin-pct"
              type="text"
              inputMode="decimal"
              placeholder="off"
              value={maxMarginPct}
              onChange={(e) => setMaxMarginPct(e.target.value)}
              disabled={bankrollGridEnabled}
            />
            <p className="text-xs text-muted-foreground">
              Refuse an entry that would push the margin in use over this share of the account (50 =
              half). Empty means no limit.
            </p>
          </div>
          {sizingIssues.length > 0 && (
            <ul className="col-span-2 space-y-1 text-xs text-destructive" role="alert">
              {sizingIssues.map((m) => (
                <li key={m}>{m}</li>
              ))}
            </ul>
          )}
        </div>

        {/* Bankroll grid (T8/T9, vibe-quant-t8nrv): an opt-in sweep over margin mode x
            leverage x cushion. Exclusive with the run-level Liquidation/Leverage/Max margin
            fields above — while it is on they are disabled and the launch sends neither. */}
        <div className="space-y-2 rounded-md border border-border bg-input/30 p-3">
          <div className="flex items-center gap-2">
            <Checkbox
              id="disc-bankroll-grid"
              checked={bankrollGridEnabled}
              onCheckedChange={(v) => setBankrollGridEnabled(v === true)}
            />
            <Label
              htmlFor="disc-bankroll-grid"
              className="cursor-pointer text-xs font-semibold uppercase tracking-wider"
            >
              Bankroll grid
            </Label>
          </div>
          {bankrollGridEnabled && (
            <div className="space-y-3">
              <div className="flex items-center gap-4">
                {BANKROLL_GRID_MODES.map((mode) => (
                  <div key={mode} className="flex items-center gap-2">
                    <Checkbox
                      id={`disc-bg-${mode}`}
                      checked={bankrollModes.includes(mode)}
                      onCheckedChange={(v) =>
                        setBankrollModes((prev) =>
                          v === true ? [...prev, mode] : prev.filter((m) => m !== mode),
                        )
                      }
                    />
                    <Label htmlFor={`disc-bg-${mode}`} className="cursor-pointer text-xs">
                      {mode === "isolated" ? "Isolated" : "Cross"}
                    </Label>
                  </div>
                ))}
              </div>
              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <Label htmlFor="disc-bg-leverages">Leverages</Label>
                  <Input
                    id="disc-bg-leverages"
                    type="text"
                    placeholder="1, 5, 10"
                    value={bankrollLeverages}
                    onChange={(e) => setBankrollLeverages(e.target.value)}
                  />
                  <p className="text-[10px] text-muted-foreground">
                    Whole numbers from 1x up, comma-separated.
                  </p>
                </div>
                <div className="space-y-2">
                  <Label htmlFor="disc-bg-cushions">Cushions (% of equity)</Label>
                  <Input
                    id="disc-bg-cushions"
                    type="text"
                    inputMode="decimal"
                    placeholder="25, 50"
                    value={bankrollMaxMarginPcts}
                    onChange={(e) => setBankrollMaxMarginPcts(e.target.value)}
                  />
                  <p className="text-[10px] text-muted-foreground">
                    Each setup's max margin in use (50 = half). List items are separated by a space,
                    "; " or ", "; write a fractional value with a dot (e.g. 25.5).
                  </p>
                </div>
              </div>
              <div className="space-y-1 text-xs">
                <p
                  className={
                    bankrollGrid.kind === "invalid" ? "text-destructive" : "text-foreground"
                  }
                >
                  {bankrollGrid.kind === "on"
                    ? `${bankrollGrid.count} setups (max ${MAX_BANKROLL_CELLS}) · about ${bankrollGrid.count}x longer`
                    : bankrollGrid.kind === "invalid"
                      ? bankrollGrid.message
                      : `up to ${MAX_BANKROLL_CELLS} setups`}
                </p>
                <p className="text-[10px] text-muted-foreground">
                  Every setup counts as a trial in the overfitting test, so a grid expects a
                  stronger champion for the same evidence.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Overfitting & Robustness */}
      <div className="rounded-lg border border-border bg-card">
        <button
          type="button"
          onClick={() => setRobustnessOpen((v) => !v)}
          className="flex w-full items-center justify-between p-4 text-left"
          aria-expanded={robustnessOpen}
        >
          <h3 className="text-sm font-semibold uppercase tracking-wider text-foreground">
            Overfitting & Robustness
          </h3>
          <div className="flex items-center gap-2">
            {(direction !== "random" ||
              evalWindows !== 3 ||
              trainTestSplit !== 0.8 ||
              numSeeds !== 1 ||
              symbolAgg !== "portfolio" ||
              exitGenes !== "fixed" ||
              wfaOosStepDays !== 0 ||
              parsedCrossWindowMonths.length > 0 ||
              immigrantFraction !== 0.15 ||
              entropyThreshold !== 0.4 ||
              !crowdingEnabled ||
              seedRunId.trim() !== "" ||
              rngSeed.trim() !== "") && (
              <Badge variant="outline" className="text-[10px]">
                modified
              </Badge>
            )}
            <span className="text-xs text-muted-foreground">{robustnessOpen ? "▾" : "▸"}</span>
          </div>
        </button>
        {robustnessOpen && (
          <div className="space-y-4 border-t border-border p-4">
            <div className="grid grid-cols-2 gap-4 md:grid-cols-3">
              <div className="space-y-2">
                <Label htmlFor="direction">Direction</Label>
                <Select
                  value={direction}
                  onValueChange={(v) => setDirection(v as "long" | "short" | "both" | "random")}
                >
                  <SelectTrigger id="direction" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="random">Random (GA picks)</SelectItem>
                    <SelectItem value="long">Long only</SelectItem>
                    <SelectItem value="short">Short only</SelectItem>
                    <SelectItem value="both">Both</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <Label htmlFor="eval-windows">Eval Windows</Label>
                <Input
                  id="eval-windows"
                  type="number"
                  min={1}
                  max={5}
                  value={evalWindows}
                  onChange={(e) => setEvalWindows(Number(e.target.value))}
                />
                <p className="text-[10px] text-muted-foreground">
                  Worst-case fitness across N train sub-windows (each must trade).
                </p>
              </div>
              <div className="space-y-2">
                <Label htmlFor="num-seeds">Num Seeds</Label>
                <Input
                  id="num-seeds"
                  type="number"
                  min={1}
                  max={7}
                  value={numSeeds}
                  onChange={(e) => setNumSeeds(Number(e.target.value))}
                />
                <p className="text-[10px] text-muted-foreground">
                  Multi-seed ensemble — median Sharpe across runs.
                </p>
              </div>
              <div className="space-y-2">
                <Label htmlFor="rng-seed">Seed</Label>
                <Input
                  id="rng-seed"
                  type="number"
                  min={0}
                  max={4294967295}
                  step={1}
                  placeholder="random"
                  value={rngSeed}
                  onChange={(e) => setRngSeed(e.target.value)}
                />
                <p className="text-[10px] text-muted-foreground">
                  Replay a run: paste its seed (multi-seed: base seed; also match num_seeds).
                </p>
              </div>
              <div className="space-y-2">
                <Label htmlFor="symbol-agg">Symbol scoring</Label>
                <Select
                  value={symbolAgg}
                  onValueChange={(v) => setSymbolAgg(v as DiscoverySymbolAgg)}
                >
                  <SelectTrigger id="symbol-agg" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="portfolio">Portfolio (default)</SelectItem>
                    <SelectItem value="worst">Worst symbol</SelectItem>
                    <SelectItem value="pooled">Pooled (all coins as one)</SelectItem>
                  </SelectContent>
                </Select>
                <p className="text-[10px] text-muted-foreground">
                  Worst symbol: each coin backtested alone, scored by the weakest — stricter, costs
                  ×N symbols.
                </p>
                <p className="text-[10px] text-muted-foreground">
                  Pooled: each coin trades on its own account and every strategy is judged as ONE
                  combined result over all coins; needs 2+ coins and NT evaluation. False-positive
                  check passed for exactly 6 coins, one seed, 4h and 1d (journal 2026-11-23).
                </p>
                {symbolAggIssues.length > 0 && (
                  <ul className="space-y-1 text-xs text-destructive" role="alert">
                    {symbolAggIssues.map((m) => (
                      <li key={m}>{m}</li>
                    ))}
                  </ul>
                )}
              </div>
              <div className="space-y-2">
                <Label htmlFor="exit-genes">Exit genes</Label>
                <Select
                  value={exitGenes}
                  onValueChange={(v) => setExitGenes(v as DiscoveryExitGenes)}
                >
                  <SelectTrigger id="exit-genes" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="fixed">Fixed % (default)</SelectItem>
                    <SelectItem value="extended">
                      Extended: ATR, trailing, safety, time exit
                    </SelectItem>
                  </SelectContent>
                </Select>
                <p className="text-[10px] text-muted-foreground">
                  Extended also evolves ATR/trailing/50% safety stops, ATR/risk-reward targets and a
                  time exit. Needs ATR sizing, and 1x leverage while liquidation is off.
                </p>
              </div>
              <div className="space-y-2">
                <Label htmlFor="train-test-split">Train/Test Split</Label>
                <Input
                  id="train-test-split"
                  type="number"
                  min={0}
                  max={0.9}
                  step={0.05}
                  value={trainTestSplit}
                  onChange={(e) => setTrainTestSplit(Number(e.target.value))}
                />
                <p className="text-[10px] text-muted-foreground">
                  Fraction used for <strong>training</strong>; the rest is a holdout that every
                  champion must pass once. 0 = no holdout (no out-of-sample gate).
                </p>
              </div>
            </div>

            <div className="space-y-2 rounded-md border border-border bg-input/30 p-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Walk-Forward Analysis
              </h4>
              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <Label htmlFor="wfa-step">OOS Step (days)</Label>
                  <Select
                    value={String(wfaOosStepDays)}
                    onValueChange={(v) => setWfaOosStepDays(Number(v))}
                  >
                    <SelectTrigger id="wfa-step" className="w-full">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="0">Off</SelectItem>
                      <SelectItem value="7">7 (weekly)</SelectItem>
                      <SelectItem value="14">14 (biweekly)</SelectItem>
                      <SelectItem value="30">30 (monthly)</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
                <div className="space-y-2">
                  <Label htmlFor="wfa-consistency">Min Consistency</Label>
                  <Input
                    id="wfa-consistency"
                    type="number"
                    min={0.5}
                    max={1}
                    step={0.05}
                    value={wfaMinConsistency}
                    onChange={(e) => setWfaMinConsistency(Number(e.target.value))}
                    disabled={wfaOosStepDays === 0}
                  />
                </div>
              </div>
            </div>

            <div className="space-y-2 rounded-md border border-border bg-input/30 p-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Cross-Window Validation
              </h4>
              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <Label htmlFor="cw-months">Month Offsets</Label>
                  <Input
                    id="cw-months"
                    type="text"
                    placeholder="e.g. 1,2,3"
                    value={crossWindowMonths}
                    onChange={(e) => setCrossWindowMonths(e.target.value)}
                  />
                  <p className="text-[10px] text-muted-foreground">
                    Comma-separated shifted-window offsets. Empty = disabled.
                  </p>
                </div>
                <div className="space-y-2">
                  <Label htmlFor="cw-min-sharpe">Min Sharpe (ann √365)</Label>
                  <Input
                    id="cw-min-sharpe"
                    type="number"
                    step={0.1}
                    placeholder="0.60 (default)"
                    value={crossWindowMinSharpe}
                    // A type=number control reports "" for text it cannot parse ("1e",
                    // "0,6" on a dot locale): badInput keeps that from reading as empty.
                    onChange={(e) => {
                      setCrossWindowMinSharpe(e.target.value);
                      setCrossWindowMinSharpeUnreadable(e.target.validity.badInput);
                    }}
                    disabled={parsedCrossWindowMonths.length === 0}
                    aria-invalid={crossWindowMinSharpeIssue !== null}
                  />
                  {crossWindowMinSharpeIssue !== null && (
                    <p className="text-[10px] text-destructive" role="alert">
                      {crossWindowMinSharpeIssue}
                    </p>
                  )}
                </div>
              </div>
            </div>

            <div className="space-y-2 rounded-md border border-border bg-input/30 p-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Diversity (advanced)
              </h4>
              <div className="grid grid-cols-2 gap-4 md:grid-cols-3">
                <div className="space-y-2">
                  <Label htmlFor="immigrant-fraction">Immigrant Fraction</Label>
                  <Input
                    id="immigrant-fraction"
                    type="number"
                    min={0}
                    max={0.3}
                    step={0.05}
                    value={immigrantFraction}
                    onChange={(e) => setImmigrantFraction(Number(e.target.value))}
                  />
                  <p className="text-[10px] text-muted-foreground">
                    Population fraction replaced when entropy is low. 0 disables.
                  </p>
                </div>
                <div className="space-y-2">
                  <Label htmlFor="entropy-threshold">Entropy Threshold</Label>
                  <Input
                    id="entropy-threshold"
                    type="number"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={entropyThreshold}
                    onChange={(e) => setEntropyThreshold(Number(e.target.value))}
                  />
                </div>
                <div className="flex items-center gap-2 pt-5">
                  <Checkbox
                    id="crowding-enabled"
                    checked={crowdingEnabled}
                    onCheckedChange={(v) => setCrowdingEnabled(v === true)}
                  />
                  <Label htmlFor="crowding-enabled" className="text-xs cursor-pointer">
                    Deterministic crowding
                  </Label>
                </div>
              </div>
            </div>

            <div className="space-y-2 rounded-md border border-border bg-input/30 p-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Warm-Start
              </h4>
              <div className="space-y-2">
                <Label htmlFor="seed-run-id">Warm-start from run</Label>
                <Select
                  value={seedRunId === "" ? "__none__" : seedRunId}
                  onValueChange={(v) => setSeedRunId(v === "__none__" ? "" : v)}
                >
                  <SelectTrigger id="seed-run-id" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="__none__">None (cold start)</SelectItem>
                    {completedJobs.length === 0 && (
                      <SelectItem value="__empty__" disabled>
                        {jobsQuery.isLoading ? "Loading..." : "No completed runs"}
                      </SelectItem>
                    )}
                    {completedJobs.map((j) => {
                      const sym = j.symbols?.[0] ?? "?";
                      const tf = j.timeframe ?? "?";
                      return (
                        <SelectItem key={j.run_id} value={String(j.run_id)}>
                          #{j.run_id} — {sym} {tf}
                          {typeof j.best_sharpe === "number"
                            ? ` — Sharpe ${fmtSharpe(j.best_sharpe)}`
                            : ""}
                        </SelectItem>
                      );
                    })}
                  </SelectContent>
                </Select>
                {selectedSeedJob && (
                  <p className="text-[10px] text-muted-foreground">
                    Source run #{selectedSeedJob.run_id}: Sharpe{" "}
                    {fmtSharpe(selectedSeedJob.best_sharpe)}
                    {typeof selectedSeedJob.best_return === "number"
                      ? ` · Return ${(selectedSeedJob.best_return * 100).toFixed(1)}%`
                      : ""}
                    . Backend rejects with 400 if compiler hash differs from current.
                  </p>
                )}
                {!selectedSeedJob && (
                  <p className="text-[10px] text-muted-foreground">
                    Load top chromosomes from a prior completed discovery run.
                  </p>
                )}
              </div>
            </div>

            <div className="space-y-2 rounded-md border border-border bg-input/30 p-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Bootstrap CI Gate (footguns)
              </h4>
              <div className="grid grid-cols-2 gap-4">
                <div className="flex items-center gap-2 pt-5">
                  <Checkbox
                    id="no-bootstrap-ci"
                    checked={noBootstrapCi}
                    onCheckedChange={(v) => setNoBootstrapCi(v === true)}
                  />
                  <Label htmlFor="no-bootstrap-ci" className="text-xs cursor-pointer">
                    Disable bootstrap CI gate
                  </Label>
                </div>
                <div className="space-y-2">
                  <Label htmlFor="bootstrap-min-sharpe">Min t-stat (CI lower bound)</Label>
                  <Input
                    id="bootstrap-min-sharpe"
                    type="number"
                    min={0}
                    step={0.1}
                    placeholder="auto (0.5 for 1m, 0.0 for 4h/1d, 1.0 otherwise)"
                    value={bootstrapMinSharpe}
                    onChange={(e) => setBootstrapMinSharpe(e.target.value)}
                    disabled={noBootstrapCi}
                  />
                </div>
              </div>
              <p className="text-[10px] text-muted-foreground">
                Low-budget runs (4h/pop=12/gens=8) rarely reach 100 trades and lose all champions to
                the CI lower-bound gate. Disable only when you know what you're doing.
              </p>
            </div>
          </div>
        )}
      </div>

      {/* ETA Estimate + Runtime Warning */}
      {(() => {
        const crossWindowMultiplier = Math.max(1, parsedCrossWindowMonths.length);
        const { totalEvals, parallelSec } = discoveryEvalEstimate({
          timeframe,
          population,
          generations,
          numSeeds,
          crossWindowMultiplier,
          gridCount: gridSetupCount(bankrollGrid),
        });
        const fmt = (s: number) => {
          if (s < 60) return `${s}s`;
          if (s < 3600) return `${Math.round(s / 60)}m`;
          const h = Math.floor(s / 3600);
          const m = Math.round((s % 3600) / 60);
          return m > 0 ? `${h}h ${m}m` : `${h}h`;
        };
        const budget = evalBudget(totalEvals, parallelSec, timeframe);
        const danger = budget === "danger";
        const warn = budget === "warn";
        const borderCls = danger
          ? "border-red-500/50 bg-red-500/10 text-red-200"
          : warn
            ? "border-amber-500/50 bg-amber-500/10 text-amber-200"
            : "border-border bg-card text-muted-foreground";
        return (
          <div className={`rounded-lg border p-3 text-xs ${borderCls}`}>
            <div className="flex items-center justify-between">
              <span>
                Total evaluations:{" "}
                <span className="font-mono font-semibold text-foreground">
                  {totalEvals.toLocaleString()}
                </span>
              </span>
              <span>~{fmt(secPerEvalFor(timeframe))}/eval</span>
            </div>
            <div className="mt-1 flex items-center justify-between">
              <span>
                Parallel ({EVAL_CORES} cores):{" "}
                <span className="font-mono font-semibold text-foreground">{fmt(parallelSec)}</span>
              </span>
            </div>
            {danger && (
              <p className="mt-1.5 text-[10px] font-medium text-red-300">
                {totalEvals.toLocaleString()} evals = ~{fmt(parallelSec)} runtime.{" "}
                {dangerAdvice(timeframe)}
              </p>
            )}
            {warn && !danger && (
              <p className="mt-1 text-[10px]">
                Consider reducing population or generations for faster iteration.
              </p>
            )}
          </div>
        );
      })()}

      {/* Launch */}
      <Button
        type="button"
        className="w-full py-3 font-semibold"
        disabled={
          launchMutation.isPending ||
          sizingIssues.length > 0 ||
          symbolAggIssues.length > 0 ||
          crossWindowMinSharpeIssue !== null
        }
        onClick={handleLaunch}
      >
        {launchMutation.isPending ? "Launching..." : "Launch Discovery"}
      </Button>
    </div>
  );
}
