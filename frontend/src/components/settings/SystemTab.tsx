import { useGetCredentialsStatusApiResearchCredentialsStatusGet } from "@/api/generated/research/research";
import { useGetSystemInfoApiSettingsSystemInfoGet } from "@/api/generated/settings/settings";
import { SettingsQueryState } from "@/components/settings/SettingsQueryState";
import { SubredditEditor } from "@/components/settings/SubredditEditor";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import { formatBytes } from "@/lib/format";

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between py-2">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      <Badge variant="secondary" className="font-mono">
        {value}
      </Badge>
    </div>
  );
}

function RedditCredentialsCard() {
  const query = useGetCredentialsStatusApiResearchCredentialsStatusGet({ source: "reddit" });
  const status = query.data?.status === 200 ? query.data.data : null;

  let badge: { variant: "default" | "secondary" | "outline"; text: string };
  let userAgent: string;
  if (query.isLoading) {
    badge = { variant: "outline", text: "Loading…" };
    userAgent = "Checking environment…";
  } else if (!status) {
    badge = { variant: "outline", text: "Unknown" };
    userAgent = "Failed to read User-Agent status.";
  } else if (status.using_default) {
    badge = { variant: "secondary", text: "Default" };
    userAgent = status.user_agent_value;
  } else {
    badge = { variant: "default", text: "Custom" };
    userAgent = status.user_agent_value;
  }

  return (
    <Card className="py-4">
      <CardContent>
        <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Research Sources
        </p>
        <div className="flex items-center justify-between py-2">
          <div className="flex flex-col gap-1">
            <span className="text-xs font-medium text-foreground">Reddit User-Agent</span>
            <code className="font-mono text-[10px] text-muted-foreground">{userAgent}</code>
          </div>
          <Badge variant={badge.variant}>{badge.text}</Badge>
        </div>
        <p className="mt-2 text-[10px] text-muted-foreground">
          Reddit scraping uses the public <code className="font-mono">.json</code> endpoint — no
          auth required, only a User-Agent. Recommended format:{" "}
          <code className="font-mono">
            &lt;platform&gt;:&lt;app-id&gt;:&lt;version&gt; (by /u/&lt;username&gt;)
          </code>
          . Set <code className="font-mono">REDDIT_USER_AGENT</code> in the environment and restart
          the backend to override the default.
        </p>
      </CardContent>
    </Card>
  );
}

export function SystemTab() {
  const query = useGetSystemInfoApiSettingsSystemInfoGet();
  const info = query.data?.data;

  if (query.isLoading || query.isError) {
    return <SettingsQueryState query={query} errorText="Failed to load system info" />;
  }

  if (!info) return null;

  const tableCounts = info.table_counts as Record<string, number>;

  return (
    <div className="space-y-6">
      <Card className="py-4">
        <CardContent>
          <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            Runtime
          </p>
          <div className="divide-y divide-border">
            <InfoRow label="Python Version" value={info.python_version} />
            <InfoRow label="NautilusTrader Version" value={info.nt_version} />
          </div>
        </CardContent>
      </Card>

      <RedditCredentialsCard />

      <SubredditEditor />

      <Card className="py-4">
        <CardContent>
          <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
            Storage
          </p>
          <div className="divide-y divide-border">
            <InfoRow label="Database Size" value={formatBytes(info.db_size_bytes)} />
            <InfoRow label="Catalog Size" value={formatBytes(info.catalog_size_bytes)} />
          </div>
        </CardContent>
      </Card>

      {Object.keys(tableCounts).length > 0 && (
        <Card className="py-4">
          <CardContent>
            <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              Table Row Counts
            </p>
            <div className="divide-y divide-border">
              {Object.entries(tableCounts)
                .sort(([a], [b]) => a.localeCompare(b))
                .map(([table, count]) => (
                  <InfoRow key={table} label={table} value={count.toLocaleString()} />
                ))}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
