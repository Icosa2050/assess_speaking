import { expect, it } from "vitest";
import type { SharingRoute } from "@/lib/api/types";
import { formatRecoveryAllowed } from "./formatRecovery";

const destination = (model: string, connection_id: string) =>
  ({ provider: "openrouter", model, connection_id, host: "openrouter.ai", local: false, mode: "paid" });
const route = (main = destination("vendor/main", "main"), backup: ReturnType<typeof destination> | null = null): SharingRoute =>
  ({ version: 1, available: true, fingerprint: "f".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: main, fallback: backup });
const report = (failed: ReturnType<typeof destination> | null) => ({ input: {
  provider: "openrouter", llm_model: "vendor/main", llm_connection_id: "main",
  cloud_routes: failed ? [{ provider: failed.provider, model: failed.model,
    connection_id: failed.connection_id, failure: "paid_tutor_format_unsupported", request_sent: true, cost_usd: 0 }] : [],
} });

it.each([
  ["main refused, unchanged", report(destination("vendor/main", "main")), route(), false],
  ["main refused, new connection", report(destination("vendor/main", "main")), route(destination("vendor/main", "new")), true],
  ["main refused, new model", report(destination("vendor/main", "main")), route(destination("vendor/other", "main")), true],
  ["backup refused, unchanged", report(destination("vendor/backup", "backup")), route(destination("vendor/main", "main"), destination("vendor/backup", "backup")), true],
  ["backup refused, changed", report(destination("vendor/backup", "backup")), route(destination("vendor/main", "main"), destination("vendor/other", "backup")), true],
  ["backup refused, removed", report(destination("vendor/backup", "backup")), route(), true],
  ["backup refused, now a different main connection for the same model", report(destination("vendor/backup", "backup")), route(destination("vendor/backup", "new")), true],
  ["backup refused, now the same connection is main", report(destination("vendor/backup", "backup")), route(destination("vendor/backup", "backup")), false],
  ["legacy report, unchanged", report(null), route(), false],
  ["legacy report, changed", report(null), route(destination("vendor/other", "main")), true],
] as const)("allows format recovery when %s", (_name, saved, current, expected) => {
  expect(formatRecoveryAllowed(saved, current)).toBe(expected);
});
