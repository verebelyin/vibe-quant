import { FALLBACK, STATE_BADGE } from "@/components/paper/SessionControl";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

interface TraderInfoProps {
  traderId: string;
  state: string;
  strategyName: string;
}

export function TraderInfo({ traderId, state, strategyName }: TraderInfoProps) {
  const normalized = state.toLowerCase();

  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <div className="flex flex-wrap items-center gap-4">
        <div className="min-w-0 flex-1">
          <p className="text-xs text-muted-foreground">Trader ID</p>
          <p className="truncate font-mono text-sm font-medium text-foreground">{traderId}</p>
        </div>
        <div>
          <p className="text-xs text-muted-foreground">Strategy</p>
          <p className="text-sm font-medium text-foreground">{strategyName || "--"}</p>
        </div>
        <div>
          <p className="text-xs text-muted-foreground">State</p>
          <Badge
            variant="outline"
            className={cn("mt-0.5 border-transparent", STATE_BADGE[normalized] ?? FALLBACK)}
          >
            {state}
          </Badge>
        </div>
      </div>
    </div>
  );
}
