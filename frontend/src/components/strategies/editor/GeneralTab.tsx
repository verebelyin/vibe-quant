import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { type DslConfig, STRATEGY_TYPES, TIMEFRAMES } from "./types";

interface GeneralTabProps {
  name: string;
  description: string;
  config: DslConfig;
  onNameChange: (name: string) => void;
  onDescriptionChange: (desc: string) => void;
  onConfigChange: (config: DslConfig) => void;
}

export function NameDescriptionField({
  id,
  nameLabel,
  name,
  description,
  onNameChange,
  onDescriptionChange,
}: {
  id: string;
  nameLabel: string;
  name: string;
  description: string;
  onNameChange: (name: string) => void;
  onDescriptionChange: (desc: string) => void;
}) {
  return (
    <>
      <div className="space-y-1.5">
        <Label htmlFor={`${id}-name`}>{nameLabel}</Label>
        <Input
          id={`${id}-name`}
          value={name}
          onChange={(e) => onNameChange(e.target.value)}
          placeholder="My Strategy"
        />
      </div>

      <div className="space-y-1.5">
        <Label htmlFor={`${id}-desc`}>Description</Label>
        <textarea
          id={`${id}-desc`}
          value={description}
          onChange={(e) => onDescriptionChange(e.target.value)}
          placeholder="Describe what this strategy does..."
          rows={3}
          className="border-input bg-background placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-ring/50 w-full rounded-md border px-3 py-2 text-sm focus-visible:ring-[3px] focus-visible:outline-1"
        />
      </div>
    </>
  );
}

export function SymbolInput({
  symbols,
  onChange,
}: {
  symbols: string[];
  onChange: (symbols: string[]) => void;
}) {
  const handleSymbolsKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === ",") {
      e.preventDefault();
      const input = e.currentTarget;
      const val = input.value.trim().toUpperCase();
      if (val && !symbols.includes(val)) {
        onChange([...symbols, val]);
      }
      input.value = "";
    }
  };

  return (
    <>
      <Input
        placeholder="Type symbol and press Enter (e.g. BTCUSDT)"
        onKeyDown={handleSymbolsKeyDown}
      />
      {symbols.length > 0 && (
        <div className="flex flex-wrap gap-1.5 pt-1">
          {symbols.map((sym) => (
            <Badge
              key={sym}
              variant="secondary"
              className="cursor-pointer hover:bg-destructive/20 hover:text-destructive"
              onClick={() => onChange(symbols.filter((s) => s !== sym))}
            >
              {sym} x
            </Badge>
          ))}
        </div>
      )}
    </>
  );
}

export function GeneralTab({
  name,
  description,
  config,
  onNameChange,
  onDescriptionChange,
  onConfigChange,
}: GeneralTabProps) {
  const updateGeneral = (patch: Partial<DslConfig["general"]>) => {
    onConfigChange({
      ...config,
      general: { ...config.general, ...patch },
    });
  };

  return (
    <div className="space-y-5">
      <NameDescriptionField
        id="strategy"
        nameLabel="Name"
        name={name}
        description={description}
        onNameChange={onNameChange}
        onDescriptionChange={onDescriptionChange}
      />

      <div className="grid grid-cols-2 gap-4">
        <div className="space-y-1.5">
          <Label>Strategy Type</Label>
          <Select
            value={config.general.strategy_type}
            onValueChange={(v) => updateGeneral({ strategy_type: v })}
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {STRATEGY_TYPES.map((t) => (
                <SelectItem key={t} value={t}>
                  {t.replace(/_/g, " ")}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-1.5">
          <Label>Timeframe</Label>
          <Select
            value={config.general.timeframe}
            onValueChange={(v) => updateGeneral({ timeframe: v })}
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {TIMEFRAMES.map((t) => (
                <SelectItem key={t} value={t}>
                  {t}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      <div className="space-y-1.5">
        <Label>Symbols</Label>
        <SymbolInput
          symbols={config.general.symbols}
          onChange={(symbols) => updateGeneral({ symbols })}
        />
      </div>

      <div className="space-y-1.5">
        <Label>Additional Timeframes</Label>
        <p className="text-xs text-muted-foreground">
          Select extra timeframes for multi-timeframe indicator evaluation.
        </p>
        <div className="flex flex-wrap gap-2 pt-1">
          {TIMEFRAMES.filter((tf) => tf !== config.general.timeframe).map((tf) => {
            const selected = (config.general.additional_timeframes ?? []).includes(tf);
            return (
              <Badge
                key={tf}
                variant={selected ? "default" : "outline"}
                className="cursor-pointer hover:bg-accent"
                onClick={() => {
                  const current = config.general.additional_timeframes ?? [];
                  const next = selected ? current.filter((t) => t !== tf) : [...current, tf];
                  updateGeneral({ additional_timeframes: next.length > 0 ? next : undefined });
                }}
              >
                {tf}
              </Badge>
            );
          })}
        </div>
      </div>
    </div>
  );
}
