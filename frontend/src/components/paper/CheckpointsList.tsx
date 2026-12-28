import { useMemo } from "react";
import { toast } from "sonner";
import { apiErrorDetail } from "@/api/client";
import type { CheckpointResponse } from "@/api/generated/models";
import {
  getGetStatusApiPaperStatusGetQueryKey,
  useGetCheckpointsApiPaperCheckpointsGet,
  useRestorePaperApiPaperRestorePost,
} from "@/api/generated/paper/paper";
import { queryClient } from "@/api/query-client";
import { FALLBACK, STATE_BADGE } from "@/components/paper/SessionControl";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

// Restore of a frozen checkpoint is the restart the HOLD alert asks for.
const FROZEN_RESTORE_TITLE =
  "Restart this trader: the new session sends no orders to Binance until its check agrees; the hold is not carried over. Protect or check positions on Binance first.";

function formatTimestamp(iso: string): string {
  return new Date(iso).toLocaleString();
}

interface CheckpointsListProps {
  traderId?: string | undefined;
  sessionActive?: boolean;
}

export function CheckpointsList({ traderId, sessionActive = false }: CheckpointsListProps = {}) {
  const { data: cpResp, isLoading } = useGetCheckpointsApiPaperCheckpointsGet(
    traderId ? { trader_id: traderId } : undefined,
    { query: { enabled: !!traderId } },
  );

  const restoreMutation = useRestorePaperApiPaperRestorePost();

  const checkpoints: CheckpointResponse[] = useMemo(() => {
    if (!cpResp) return [];
    if (cpResp.status === 200) return cpResp.data;
    return [];
  }, [cpResp]);

  function handleRestore() {
    if (!traderId) return;
    if (sessionActive) {
      toast.error("Stop the active session before restoring");
      return;
    }
    restoreMutation.mutate(
      { data: { trader_id: traderId } },
      {
        onSuccess: (resp) => {
          if (resp.status === 201) {
            toast.success("Paper session restored", {
              description: `Trader: ${traderId}`,
            });
            queryClient.invalidateQueries({
              queryKey: getGetStatusApiPaperStatusGetQueryKey(),
            });
          }
        },
        onError: (err: unknown) => {
          toast.error("Restore failed", {
            description:
              apiErrorDetail(err) ?? (err instanceof Error ? err.message : "Restore failed"),
          });
        },
      },
    );
  }

  const restoreDisabled = sessionActive || restoreMutation.isPending || !traderId;

  return (
    <div className="space-y-3">
      <h2 className="text-sm font-semibold text-foreground">Checkpoints</h2>

      {!traderId ? (
        <p className="text-xs text-muted-foreground">Active session required.</p>
      ) : isLoading ? (
        <p className="text-xs text-muted-foreground">Loading checkpoints...</p>
      ) : checkpoints.length === 0 ? (
        <p className="text-xs text-muted-foreground">No checkpoints recorded.</p>
      ) : (
        <div className="space-y-2">
          {checkpoints.map((cp, idx) => {
            const normalized = cp.state.toLowerCase();
            const badgeCls = STATE_BADGE[normalized] ?? FALLBACK;
            const isLatest = idx === 0;
            return (
              <div
                // biome-ignore lint/suspicious/noArrayIndexKey: timestamps have 1s precision and the API exposes no checkpoint id; two checkpoints can share a second
                key={`${cp.timestamp}-${idx}`}
                className="flex items-start justify-between gap-3 rounded-md border border-border bg-card px-4 py-3"
              >
                <div className="space-y-1">
                  <p className="font-mono text-xs text-foreground">
                    {formatTimestamp(cp.timestamp)}
                  </p>
                  {cp.halt_reason && (
                    <p className="text-xs text-yellow-600">Halt: {cp.halt_reason}</p>
                  )}
                  {cp.error_message && (
                    <p className="text-xs text-red-600">Error: {cp.error_message}</p>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="outline" className={cn("border-transparent", badgeCls)}>
                    {cp.state}
                  </Badge>
                  {isLatest && (
                    <Button
                      type="button"
                      size="xs"
                      variant="outline"
                      disabled={restoreDisabled}
                      onClick={handleRestore}
                      title={
                        sessionActive
                          ? "Stop the active session first"
                          : normalized === "frozen"
                            ? FROZEN_RESTORE_TITLE
                            : "Start a new session reusing this trader's last config + latest checkpoint"
                      }
                    >
                      {restoreMutation.isPending ? "Restoring..." : "Restore"}
                    </Button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
