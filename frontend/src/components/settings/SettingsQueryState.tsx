import { LoadingSpinner } from "@/components/ui/LoadingSpinner";

interface SettingsQuery {
  isLoading: boolean;
  isError: boolean;
}

export function SettingsQueryState({
  query,
  errorText,
}: {
  query: SettingsQuery;
  errorText: string;
}) {
  if (query.isLoading) {
    return (
      <div className="flex justify-center py-12">
        <LoadingSpinner size="lg" />
      </div>
    );
  }
  if (query.isError) {
    return (
      <div className="rounded-lg border border-destructive/50 bg-destructive/10 p-4 text-destructive">
        <p className="font-medium">{errorText}</p>
      </div>
    );
  }
  return null;
}
