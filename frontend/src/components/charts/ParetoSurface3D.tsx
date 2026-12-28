import { useMemo } from "react";
import LazyPlot from "./LazyPlot";

const BG_COLOR = "#1a1a2e";
const FONT_COLOR = "#a0a0b8";
const GRID_COLOR = "#2a2a3e";
const NON_PARETO_COLOR = "#555570";
const PARETO_COLOR = "#3b82f6";

export interface ParetoPoint {
  sharpe_ratio: number;
  max_drawdown: number;
  total_return: number;
  is_pareto_optimal: boolean;
}

export interface ParetoSurface3DProps {
  data: ParetoPoint[];
  height?: number;
  className?: string;
}

function makeTrace(
  points: ParetoPoint[],
  name: string,
  marker: { size: number; color: string; opacity: number },
) {
  return {
    type: "scatter3d" as const,
    mode: "markers" as const,
    name,
    x: points.map((d) => d.max_drawdown),
    y: points.map((d) => d.sharpe_ratio),
    z: points.map((d) => d.total_return),
    marker,
    hovertemplate: "Drawdown: %{x:.2%}<br>Sharpe: %{y:.2f}<br>Return: %{z:.2%}<extra></extra>",
  };
}

export default function ParetoSurface3D({ data, height = 500, className }: ParetoSurface3DProps) {
  const plotData = useMemo(() => {
    const pareto = data.filter((d) => d.is_pareto_optimal);
    const nonPareto = data.filter((d) => !d.is_pareto_optimal);

    const traces: Parameters<typeof LazyPlot>[0]["data"] = [];

    if (nonPareto.length > 0) {
      traces.push(
        makeTrace(nonPareto, "Non-optimal", {
          size: 3,
          color: NON_PARETO_COLOR,
          opacity: 0.3,
        }),
      );
    }

    if (pareto.length > 0) {
      traces.push(
        makeTrace(pareto, "Pareto optimal", {
          size: 5,
          color: PARETO_COLOR,
          opacity: 0.9,
        }),
      );
    }

    return traces;
  }, [data]);

  const layout = useMemo(
    () => ({
      paper_bgcolor: BG_COLOR,
      plot_bgcolor: BG_COLOR,
      font: { color: FONT_COLOR },
      margin: { l: 0, r: 0, t: 32, b: 0 },
      scene: {
        xaxis: {
          title: { text: "Max Drawdown", font: { color: FONT_COLOR } },
          tickfont: { color: FONT_COLOR },
          gridcolor: GRID_COLOR,
          zerolinecolor: GRID_COLOR,
        },
        yaxis: {
          title: { text: "Sharpe (ann √365)", font: { color: FONT_COLOR } },
          tickfont: { color: FONT_COLOR },
          gridcolor: GRID_COLOR,
          zerolinecolor: GRID_COLOR,
        },
        zaxis: {
          title: { text: "Total Return", font: { color: FONT_COLOR } },
          tickfont: { color: FONT_COLOR },
          gridcolor: GRID_COLOR,
          zerolinecolor: GRID_COLOR,
        },
        bgcolor: BG_COLOR,
        camera: {
          eye: { x: 1.6, y: -1.6, z: 0.8 },
          center: { x: 0, y: 0, z: -0.1 },
        },
      },
      legend: {
        font: { color: FONT_COLOR },
        bgcolor: "transparent",
      },
    }),
    [],
  );

  return (
    <div className={className}>
      <LazyPlot
        data={plotData}
        layout={layout}
        config={{ responsive: true, displayModeBar: true, displaylogo: false }}
        style={{ width: "100%", height }}
        useResizeHandler
      />
    </div>
  );
}
