import { useMemo } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { EquityCurvePoint } from "@/api/generated/models/equityCurvePoint";
import { computeRollingSharpe, type SharpePoint } from "@/lib/equity";
import { formatChartDate } from "@/lib/time";

interface RollingSharpeChartProps {
  data: EquityCurvePoint[];
  height?: number;
}

interface TooltipPayloadEntry {
  value: number;
  payload: SharpePoint;
}

function CustomTooltip({ active, payload }: { active?: boolean; payload?: TooltipPayloadEntry[] }) {
  if (!active || !payload?.length) return null;
  const point = payload[0]!;
  return (
    <div className="rounded-md border border-border bg-background px-3 py-2 text-sm shadow-md">
      <p className="text-muted-foreground">
        {new Date(point.payload.timestamp).toLocaleDateString()}
      </p>
      <p className="font-medium text-foreground">Sharpe: {point.value.toFixed(3)} (ann √365)</p>
    </div>
  );
}

export function RollingSharpeChart({ data, height = 300 }: RollingSharpeChartProps) {
  const sharpeData = useMemo(() => computeRollingSharpe(data, 30), [data]);

  if (sharpeData.length === 0) {
    return (
      <p className="py-8 text-center text-sm text-muted-foreground">
        Not enough data for 30-day rolling Sharpe.
      </p>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={sharpeData} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
        <XAxis
          dataKey="timestamp"
          tickFormatter={formatChartDate}
          stroke="hsl(var(--muted-foreground))"
          fontSize={12}
          tickLine={false}
          axisLine={false}
        />
        <YAxis
          stroke="hsl(var(--muted-foreground))"
          fontSize={12}
          tickLine={false}
          axisLine={false}
          width={50}
        />
        <Tooltip content={<CustomTooltip />} />
        <ReferenceLine y={0} stroke="hsl(var(--muted-foreground))" strokeDasharray="4 4" />
        <Line
          type="monotone"
          dataKey="sharpe"
          stroke="#8b5cf6"
          strokeWidth={1.5}
          dot={false}
          activeDot={{ r: 3, fill: "#8b5cf6" }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
