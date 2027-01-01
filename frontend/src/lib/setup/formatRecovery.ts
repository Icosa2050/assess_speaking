import type { SharingDestination, SharingRoute } from "@/lib/api/types";

const object = (value: unknown): Record<string, unknown> =>
  value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};

/** A refused JSON format blocks only a retry that would start with the refusing destination. */
export function formatRecoveryAllowed(report: unknown, route?: SharingRoute | null): boolean {
  if (!route?.available) return false;
  const input = object(object(report).input);
  const routes = input.cloud_routes;
  const failed = Array.isArray(routes) ? [...routes].reverse().map(object)
    .find(item => item.failure === "paid_tutor_format_unsupported" &&
      typeof item.provider === "string" && typeof item.model === "string") : undefined;
  const same = (destination: SharingDestination, saved: Record<string, unknown>) =>
    destination.provider === saved.provider && destination.model === saved.model &&
    (!saved.connection_id || destination.connection_id === saved.connection_id);
  if (!failed) return route.analysis.provider !== input.provider ||
    (Boolean(input.llm_model) && route.analysis.model !== input.llm_model) ||
    (Boolean(input.llm_connection_id) && route.analysis.connection_id !== input.llm_connection_id);
  const failedPrimary = input.provider === failed.provider && input.llm_model === failed.model &&
    (!input.llm_connection_id || input.llm_connection_id === failed.connection_id);
  if (failedPrimary) return !same(route.analysis, failed);
  // The backup refused. A retry tries the main Tutor first, even when the backup is unchanged.
  return route.analysis.provider !== failed.provider || route.analysis.model !== failed.model;
}
