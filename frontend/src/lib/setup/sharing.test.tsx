import "@testing-library/jest-dom/vitest";

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { CloudConsentDetails, cloudConsentKey, requiresCloudConsent } from "./sharing";
import type { SharingRoute } from "@/lib/api/types";

describe("cloud consent route", () => {
  it("discloses a direct provider and the configured fallback from the confirmed route", () => {
    const route: SharingRoute = { version: 1, available: true, fingerprint: "d".repeat(64),
      audio: { provider: "local", model: "large-v3-turbo", connection_id: "", host: "", local: true, mode: "" },
      analysis: { provider: "chatgpt", model: "gpt-test", connection_id: "account", host: "chatgpt.com", local: false, mode: "" },
      fallback: { provider: "openrouter", model: "vendor/fallback", connection_id: "fallback", host: "openrouter.ai", local: false, mode: "paid" },
    };
    render(<CloudConsentDetails route={route} locale="en" />);
    expect(screen.getByText(/chatgpt at chatgpt.com \(gpt-test\)/i)).toBeVisible();
    expect(screen.getByText(/openrouter at openrouter.ai \(vendor\/fallback, paid\)/i)).toBeVisible();
    expect(screen.getByText(/recording and audio stay on this device/i)).toBeVisible();
    expect(requiresCloudConsent(route)).toBe(true);
    expect(cloudConsentKey({ ...route, fingerprint: "e".repeat(64) })).not.toBe(cloudConsentKey(route));
  });
});
