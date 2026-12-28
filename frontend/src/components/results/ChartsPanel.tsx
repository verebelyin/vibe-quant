import { type ReactNode, useMemo } from "react";
import type {
  BacktestResultResponse,
  DrawdownPoint,
  EquityCurvePoint,
  TradeResponse,
} from "@/api/generated/models";
import {
  useGetDrawdownApiResultsRunsRunIdDrawdownGet,
  useGetEquityCurveApiResultsRunsRunIdEquityCurveGet,
  useGetRunSummaryApiResultsRunsRunIdGet,
  useGetTradesApiResultsRunsRunIdTradesGet,
} from "@/api/generated/results/results";
import DrawdownChart from "@/components/charts/DrawdownChart";
import EquityCurveChart from "@/components/charts/EquityCurveChart";
import type { PerformanceMetric } from "@/components/charts/PerformanceRadar";
import PerformanceRadar from "@/components/charts/PerformanceRadar";
import TradeDistributionChart from "@/components/charts/TradeDistributionChart";
import { DailyReturnsChart } from "@/components/results/DailyReturnsChart";
import { MonthlyReturnsHeatmap } from "@/components/results/MonthlyReturnsHeatmap";
import { RollingSharpeChart } from "@/components/results/RollingSharpeChart";
import { TradeScatterPlots } from "@/components/results/TradeScatterPlots";
import { YearlyReturnsChart } from "@/components/results/YearlyReturnsChart";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { sharpeDisplay } from "@/lib/metrics";

interface ChartsPanelProps {
  runId: number;
}

function ChartSkeleton({ height = 300 }: { height?: number }) {
  return <Skeleton className="w-full rounded-xl" style={{ height }} />;
}

function ChartTab({
  loading,
  empty,
  emptyMessage,
  skeletonHeight,
  children,
}: {
  loading: boolean;
  empty: boolean;
  emptyMessage: string;
  skeletonHeight?: number | undefined;
  children: ReactNode;
}) {
  if (loading) return <ChartSkeleton height={skeletonHeight ?? 300} />;
  if (empty) {
    return <p className="py-8 text-center text-sm text-muted-foreground">{emptyMessage}</p>;
  }
  return <>{children}</>;
}

export function ChartsPanel({ runId }: ChartsPanelProps) {
  const equityQuery = useGetEquityCurveApiResultsRunsRunIdEquityCurveGet(runId);
  const drawdownQuery = useGetDrawdownApiResultsRunsRunIdDrawdownGet(runId);
  const summaryQuery = useGetRunSummaryApiResultsRunsRunIdGet(runId);
  const tradesQuery = useGetTradesApiResultsRunsRunIdTradesGet(runId);

  const equityData = (equityQuery.data?.data ?? []) as EquityCurvePoint[];
  const drawdownData = (drawdownQuery.data?.data ?? []) as DrawdownPoint[];
  const summary = summaryQuery.data?.data as BacktestResultResponse | undefined;
  const trades = tradesQuery.data?.data as TradeResponse[] | undefined;

  const distributionTrades = useMemo(() => {
    if (!trades) return [];
    return trades
      .filter((t) => t.roi_percent != null)
      .map((t) => ({
        roi_percent: t.roi_percent as number,
        direction: t.direction,
      }));
  }, [trades]);

  const radarMetrics: PerformanceMetric[] = useMemo(() => {
    if (!summary) return [];
    return [
      { label: "Sharpe", value: sharpeDisplay(summary.sharpe_ratio) ?? 0, max: 4 },
      { label: "Sortino", value: sharpeDisplay(summary.sortino_ratio) ?? 0, max: 6 },
      { label: "Win Rate", value: (summary.win_rate ?? 0) * 100, max: 100 },
      { label: "Profit Factor", value: summary.profit_factor ?? 0, max: 5 },
      { label: "Calmar", value: summary.calmar_ratio ?? 0, max: 5 },
      // total_return is a fraction → percent for the 0-200% axis
      { label: "Return", value: Math.min((summary.total_return ?? 0) * 100, 200), max: 200 },
    ];
  }, [summary]);

  return (
    <Tabs defaultValue="equity">
      <TabsList className="flex-wrap">
        <TabsTrigger value="equity">Equity</TabsTrigger>
        <TabsTrigger value="drawdown">Drawdown</TabsTrigger>
        <TabsTrigger value="distribution">Distribution</TabsTrigger>
        <TabsTrigger value="performance">Performance</TabsTrigger>
        <TabsTrigger value="rolling-sharpe">Rolling Sharpe</TabsTrigger>
        <TabsTrigger value="yearly">Yearly</TabsTrigger>
        <TabsTrigger value="monthly">Monthly</TabsTrigger>
        <TabsTrigger value="daily">Daily</TabsTrigger>
        <TabsTrigger value="scatter">Scatter</TabsTrigger>
      </TabsList>

      <TabsContent value="equity" className="pt-4">
        <ChartTab
          loading={equityQuery.isLoading}
          empty={equityData.length === 0}
          emptyMessage="No equity curve data available."
        >
          <EquityCurveChart data={equityData} height={350} />
        </ChartTab>
      </TabsContent>

      <TabsContent value="drawdown" className="pt-4">
        <ChartTab
          loading={drawdownQuery.isLoading}
          empty={drawdownData.length === 0}
          emptyMessage="No drawdown data available."
          skeletonHeight={250}
        >
          <DrawdownChart data={drawdownData} height={300} />
        </ChartTab>
      </TabsContent>

      <TabsContent value="distribution" className="pt-4">
        <ChartTab
          loading={tradesQuery.isLoading}
          empty={distributionTrades.length === 0}
          emptyMessage="No trade distribution data available."
        >
          <TradeDistributionChart trades={distributionTrades} height={350} />
        </ChartTab>
      </TabsContent>

      <TabsContent value="performance" className="pt-4">
        <ChartTab
          loading={summaryQuery.isLoading}
          empty={radarMetrics.length === 0}
          emptyMessage="No performance data available."
        >
          <PerformanceRadar metrics={radarMetrics} height={350} />
        </ChartTab>
      </TabsContent>

      <TabsContent value="rolling-sharpe" className="pt-4">
        <ChartTab
          loading={equityQuery.isLoading}
          empty={equityData.length === 0}
          emptyMessage="No equity data for rolling Sharpe."
        >
          <RollingSharpeChart data={equityData} height={350} />
        </ChartTab>
      </TabsContent>

      <TabsContent value="yearly" className="pt-4">
        <ChartTab
          loading={equityQuery.isLoading}
          empty={equityData.length === 0}
          emptyMessage="No equity data for yearly returns."
        >
          <YearlyReturnsChart data={equityData} height={350} />
        </ChartTab>
      </TabsContent>

      <TabsContent value="monthly" className="pt-4">
        <MonthlyReturnsHeatmap runId={runId} height={400} />
      </TabsContent>

      <TabsContent value="daily" className="pt-4">
        <ChartTab
          loading={equityQuery.isLoading}
          empty={equityData.length === 0}
          emptyMessage="No equity data for daily returns."
        >
          <DailyReturnsChart data={equityData} height={350} />
        </ChartTab>
      </TabsContent>

      <TabsContent value="scatter" className="pt-4">
        <ChartTab
          loading={tradesQuery.isLoading}
          empty={!trades || trades.length === 0}
          emptyMessage="No trade data for scatter plots."
        >
          <TradeScatterPlots trades={trades ?? []} height={300} />
        </ChartTab>
      </TabsContent>
    </Tabs>
  );
}
