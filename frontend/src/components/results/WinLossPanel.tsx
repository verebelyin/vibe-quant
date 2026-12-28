import type { BacktestResultResponse } from "@/api/generated/models";
import { useGetRunSummaryApiResultsRunsRunIdGet } from "@/api/generated/results/results";
import { fmt, MetricsSkeleton, trend } from "@/components/results/MetricsPanel";
import { MetricCard } from "@/components/ui";

interface WinLossPanelProps {
  runId: number;
}

export function WinLossPanel({ runId }: WinLossPanelProps) {
  const query = useGetRunSummaryApiResultsRunsRunIdGet(runId);
  const data = query.data?.data as BacktestResultResponse | undefined;

  if (query.isLoading) {
    return <MetricsSkeleton count={6} />;
  }

  if (query.isError || !data) return null;

  const payoffRatio =
    data.avg_win != null && data.avg_loss != null && data.avg_loss !== 0
      ? Math.abs(data.avg_win / data.avg_loss)
      : null;

  return (
    <div>
      <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-muted-foreground">
        Win / Loss Analysis
      </h3>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
        <MetricCard label="Avg Win" value={fmt(data.avg_win)} trend={trend(data.avg_win)} />
        <MetricCard label="Avg Loss" value={fmt(data.avg_loss)} trend="down" />
        <MetricCard label="Largest Win" value={fmt(data.largest_win)} trend="up" />
        <MetricCard label="Largest Loss" value={fmt(data.largest_loss)} trend="down" />
        <MetricCard label="Max Consec. Wins" value={data.max_consecutive_wins ?? "N/A"} />
        <MetricCard label="Max Consec. Losses" value={data.max_consecutive_losses ?? "N/A"} />
        <MetricCard
          label="Payoff Ratio"
          value={fmt(payoffRatio)}
          trend={payoffRatio != null ? (payoffRatio >= 1 ? "up" : "down") : "neutral"}
          subtitle="Avg Win / Avg Loss"
        />
      </div>
    </div>
  );
}
