import { expect, it, vi } from "vitest";
import type { SharingRoute } from "@/lib/api/types";

vi.mock("@/lib/setup/tutorCapabilities", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/setup/tutorCapabilities")>(), LOCAL_TUTOR_ENABLED: false,
}));

import { assessmentFeedbackRestriction } from "./assessmentAgePolicy";

const route = (provider: string, local: boolean): SharingRoute => ({
  version: 1, available: true, fingerprint: "a".repeat(64),
  audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
  analysis: { provider, model: "test", connection_id: "tutor", host: local ? "localhost" : "ollama.com",
    local, mode: "" },
  fallback: null,
});

it("blocks a custom localhost Tutor in release but permits adult Ollama Cloud", () => {
  expect(assessmentFeedbackRestriction("18_plus", route("openai_compatible", true), "openrouter"))
    .toBe("primary_setup.practice_only_tutor");
  expect(assessmentFeedbackRestriction("18_plus", route("ollama", false), "openrouter")).toBeNull();
});
