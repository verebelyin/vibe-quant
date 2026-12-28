import type { ErrorComponentProps } from "@tanstack/react-router";
import { ErrorReportView } from "@/components/ErrorBoundary";

export function RouteErrorComponent({ error, reset }: ErrorComponentProps) {
  const err = error instanceof Error ? error : new Error(String(error));

  return (
    <div
      style={{
        minHeight: "60vh",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "2rem",
      }}
    >
      <ErrorReportView
        error={err}
        secondaryAction={{ label: "Retry", onClick: reset }}
        stackMaxHeight="280px"
      />
    </div>
  );
}
