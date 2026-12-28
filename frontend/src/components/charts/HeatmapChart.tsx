import { useMemo } from "react";
import LazyPlot from "./LazyPlot";

const BG_COLOR = "#1a1a2e";
const FONT_COLOR = "#a0a0b8";
const GRID_COLOR = "#2a2a3e";

export interface HeatmapChartProps {
  data: { x: string[]; y: string[]; z: number[][] };
  title?: string;
  height?: number;
  className?: string;
}

export default function HeatmapChart({ data, title, height = 400, className }: HeatmapChartProps) {
  const plotData = useMemo(
    () => [
      {
        type: "heatmap" as const,
        x: data.x,
        y: data.y,
        z: data.z,
        colorscale: "RdBu" as const,
        reversescale: true,
        colorbar: {
          tickfont: { color: FONT_COLOR },
        },
      },
    ],
    [data],
  );

  const layout = useMemo(
    () => ({
      ...(title ? { title: { text: title, font: { color: FONT_COLOR, size: 14 } } } : {}),
      paper_bgcolor: BG_COLOR,
      plot_bgcolor: BG_COLOR,
      font: { color: FONT_COLOR },
      margin: { l: 80, r: 40, t: title ? 48 : 16, b: 80 },
      xaxis: {
        tickfont: { color: FONT_COLOR },
        gridcolor: GRID_COLOR,
      },
      yaxis: {
        tickfont: { color: FONT_COLOR },
        gridcolor: GRID_COLOR,
      },
    }),
    [title],
  );

  return (
    <div className={className}>
      <LazyPlot
        data={plotData}
        layout={layout}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: "100%", height }}
        useResizeHandler
      />
    </div>
  );
}
