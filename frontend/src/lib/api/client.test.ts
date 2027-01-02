import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as navigation from "@/lib/navigation";
import { createApiClient, type TakeApprovalPreview } from "./client";
import { AssessmentAgeError } from "@/lib/setup/assessmentAgePolicy";
import type { AssessmentCreateRequest, SharingRoute } from "./types";

const jsonResponse = (payload: unknown) =>
  new Response(JSON.stringify(payload), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });

describe("api client", () => {
  let fetchMock: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    window.localStorage.setItem("vostavo.tutor.feedback-mode.v1", "openrouter");
    fetchMock = vi.fn(async () => jsonResponse({ payload: {} }));
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    window.localStorage.removeItem("vostavo.setup.age-band.v1");
    window.localStorage.removeItem("vostavo.tutor.feedback-mode.v1");
    Reflect.deleteProperty(window, "__VOSTAVO_DESKTOP__");
    vi.unstubAllGlobals();
  });

  it.each([
    [{ detail: { code: "media_decode_error", detail: "Audio could not be decoded" } }, "media_decode_error", "Audio could not be decoded"],
    [{ code: "recording_too_short", detail: "Recording is too short" }, "recording_too_short", "Recording is too short"],
    [{ error: { code: "storage_error", message: "Disk is full" } }, "storage_error", "Disk is full"],
    [{ detail: "Invalid audio container" }, "validation_error", "Invalid audio container"],
  ])("retains the specific error from each backend envelope", async (payload, code, detail) => {
    fetchMock.mockResolvedValueOnce(new Response(JSON.stringify(payload), { status: 422, statusText: "Unprocessable Entity" }));
    await expect(createApiClient("http://localhost:8771").getHealth()).rejects.toMatchObject({ code, detail });
  });

  it("retains the running resume job ID from a conflict", async () => {
    fetchMock.mockResolvedValueOnce(new Response(JSON.stringify({ detail: {
      code: "resume_running", detail: "Feedback is still running", assessment_id: "asmt_running",
      provider: "openrouter", model: "vendor/old",
    } }), { status: 409 }));
    await expect(createApiClient("http://localhost:8771").getHealth()).rejects.toMatchObject({
      code: "resume_running", assessmentId: "asmt_running", responseStatus: 409,
      resumeProvider: "openrouter", resumeModel: "vendor/old",
    });
  });

  it("uses the desktop URL even when the bridge arrives after client creation", async () => {
    const client = createApiClient();
    Object.assign(window, {
      __VOSTAVO_DESKTOP__: { apiBaseUrl: "http://127.0.0.1:54321/" },
    });

    await client.getHealth();
    expect(fetchMock).toHaveBeenLastCalledWith(
      "http://127.0.0.1:54321/v1/health",
      expect.any(Object),
    );

    Object.assign(window, {
      __VOSTAVO_DESKTOP__: { apiBaseUrl: "http://127.0.0.1:54322" },
    });
    await client.getHistory();
    expect(fetchMock).toHaveBeenLastCalledWith(
      "http://127.0.0.1:54322/v1/history",
      expect.any(Object),
    );
  });

  it("preserves an explicit client URL when a desktop bridge exists", async () => {
    Object.assign(window, {
      __VOSTAVO_DESKTOP__: { apiBaseUrl: "http://127.0.0.1:54321" },
    });
    await createApiClient("http://localhost:8771").getHealth();
    expect(fetchMock).toHaveBeenLastCalledWith(
      "http://localhost:8771/v1/health",
      expect.any(Object),
    );
  });

  it("encodes dynamic history path segments", async () => {
    const client = createApiClient("http://localhost:8771");

    await client.getHistoryDetail("session/one two");

    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8771/v1/history/session%2Fone%20two",
      expect.any(Object),
    );
  });

  it("keeps learner text out of preview and binds approval to the exact quoted maximum", async () => {
    const client = createApiClient("http://localhost:8771");
    const quote = { status: "approval_required", fingerprint: "a".repeat(64),
      route: { available: true, version: 1, fingerprint: "route", audio: { local: true },
        analysis: { local: false, provider: "openrouter" }, fallback: null },
      shared_text: { transcript: "Private learner text", language: "en", feedback_language: "it",
        target_cefr: "B2", theme: "Private topic", target_duration_sec: 90, recent_errors: [] },
      quote: { max_usd: "0.014", recipient: "OpenRouter", status: "verified" },
    } as unknown as TakeApprovalPreview;
    fetchMock.mockResolvedValueOnce(jsonResponse(quote)).mockResolvedValueOnce(
      jsonResponse({ request_id: "one", expires_in_sec: 600 }));
    await client.previewTake("take/one");
    await client.approveTake("take/one", quote, "one");
    const [previewUrl, previewInit] = fetchMock.mock.calls[0];
    const [approveUrl, approveInit] = fetchMock.mock.calls[1];
    expect(previewUrl).toBe("http://localhost:8771/v1/takes/take%2Fone/feedback");
    expect(previewInit.body).toBeUndefined();
    expect(approveUrl).toBe("http://localhost:8771/v1/takes/take%2Fone/feedback/approve");
    expect(JSON.parse(approveInit.body)).toEqual({ request_id: "one", fingerprint: quote.fingerprint,
      accepted_max_usd: "0.014" });
    expect(JSON.stringify(fetchMock.mock.calls)).not.toContain("Private learner text");
  });

  it.each([
    ["online", "approval_required"], ["defer", "approval_required"],
    ["online", "ready"], ["defer", "ready"],
  ] as const)("sends an already ready transcript once with %s saved for future audio (%s)", async (stored, status) => {
    window.localStorage.setItem("vostavo.transcription.v1", stored);
    const client = createApiClient("http://localhost:8771");
    const preview = { status, fingerprint: "a".repeat(64), route: { available: true,
      analysis: { provider: "openrouter", local: status === "ready" }, audio: { local: true }, fallback: null },
    } as unknown as TakeApprovalPreview;
    fetchMock.mockResolvedValueOnce(jsonResponse({ assessment_id: "one", status: "queued" }));
    const result = await client.analyseTake("saved", preview, () => "openrouter", "request-one");
    expect(result).toMatchObject({ assessment_id: "one" });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe("http://localhost:8771/v1/takes/saved/feedback");
    expect(options.method).toBe("POST");
    expect(options.headers["X-Vostavo-Audio-Route"]).toBe("local");
    expect(JSON.parse(options.body)).toEqual({ request_id: "request-one", fingerprint: preview.fingerprint });
    window.localStorage.removeItem("vostavo.transcription.v1");
  });

  it("keeps one saved-text POST waiting past the default ten seconds", async () => {
    vi.useFakeTimers();
    try {
      const preview = { status: "ready", fingerprint: "a".repeat(64), route: cloudRoute } as const;
      fetchMock.mockImplementationOnce(async (_url, init: RequestInit) => new Promise<Response>((resolve, reject) => {
        init.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
        setTimeout(() => resolve(jsonResponse({ assessment_id: "one", status: "queued" })), 11_000);
      }));
      const result = createApiClient("http://localhost:8771")
        .analyseTake("saved", preview, () => "openrouter", "request-one")
        .then(value => ({ value }), error => ({ error }));
      await vi.advanceTimersByTimeAsync(11_000);
      await expect(result).resolves.toMatchObject({ value: { assessment_id: "one" } });
      expect(fetchMock).toHaveBeenCalledTimes(1);
    } finally { vi.useRealTimers(); }
  });

  it("distinguishes explicit Tutor and practice previews from the saved choice", async () => {
    window.localStorage.setItem("vostavo.tutor.feedback-mode.v1", "chatgpt_handoff");
    const client = createApiClient("http://localhost:8771");
    await client.getReadiness();
    await client.getReadiness(undefined, "openrouter");
    await client.getReadiness(undefined, "chatgpt_handoff");
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      "http://localhost:8771/v1/readiness",
      "http://localhost:8771/v1/readiness?feedback_mode=openrouter",
      "http://localhost:8771/v1/readiness?feedback_mode=chatgpt_handoff",
    ]);
  });

  it("sends only preference fields to the preferences endpoint", async () => {
    const request = { ui_locale: "fr", whisper_model: "tiny" };
    await createApiClient("http://localhost:8771").patchRuntimePreferences(request);
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8771/v1/runtime/preferences",
      expect.objectContaining({ method: "PATCH", body: JSON.stringify(request) }),
    );
  });

  it("keeps the OpenRouter connection probe browser deadline above health and capability limits", async () => {
    vi.useFakeTimers();
    try {
      await createApiClient("http://localhost:8771").postRuntimeSettingsTestConnection({ connection: {
        provider_choice: "openrouter", label: "Tutor", model: "vendor/paid", base_url: "https://openrouter.ai/api/v1",
      } });
      const signal = (fetchMock.mock.lastCall?.[1] as RequestInit).signal as AbortSignal;
      vi.advanceTimersByTime(70_000);
      expect(signal.aborted).toBe(false);
      vi.advanceTimersByTime(80_000);
      expect(signal.aborted).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("encodes dynamic assessment path segments", async () => {
    const client = createApiClient("http://localhost:8771");

    await client.getAssessmentStatus("asmt/one two");
    await client.cancelAssessment("asmt/one two");

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "http://localhost:8771/v1/assessments/asmt%2Fone%20two",
      expect.any(Object),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "http://localhost:8771/v1/assessments/asmt%2Fone%20two/cancel",
      expect.any(Object),
    );
  });

  it("looks up a retained history resume by report and receipt without client audio identity", async () => {
    await createApiClient("http://localhost:8771").getHistoryResumeByRequest("session/one", "receipt two", "a".repeat(64));
    expect(fetchMock).toHaveBeenCalledWith(
      `http://localhost:8771/v1/history/session%2Fone/resume-request/receipt%20two?sharing_fingerprint=${"a".repeat(64)}`,
      expect.objectContaining({ method: "GET" }),
    );
  });

  const cloudRoute: SharingRoute = { version: 1, available: true, fingerprint: "a".repeat(64),
    audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "openrouter", model: "model:free", connection_id: "account", host: "openrouter.ai", local: false, mode: "free" },
    fallback: null };
  const assessment: AssessmentCreateRequest = {
    audio_id: "audio", whisper: "small", provider: "openrouter", llm_model: "model:free",
    expected_language: "en", feedback_language: "en", speaker_id: "learner", task_family: "free_monologue",
    theme: "Practice", target_duration_sec: 60, cloud_feedback_consent: true,
  };

  it.each(["local", "defer", "online"])("sends saved words on the local route with %s stored", async choice => {
    localStorage.setItem("vostavo.transcription.v1", choice);
    const build = vi.spyOn(navigation, "INTERNAL_V5", "get").mockReturnValue(true);
    try {
      const client = createApiClient("http://localhost:8771");
      const route = { ...cloudRoute, available: true as const, analysis: { ...cloudRoute.analysis!, local: true },
        audio: cloudRoute.audio! };
      await client.analyseTake("saved", { status: "ready", route, fingerprint: route.fingerprint }, () => "openrouter", "one");
      expect(fetchMock).toHaveBeenCalledOnce();
      const [url, init] = fetchMock.mock.calls[0];
      expect(url).toBe("http://localhost:8771/v1/takes/saved/feedback");
      expect(init.headers["X-Vostavo-Audio-Route"]).toBe("local");
      expect(JSON.parse(init.body)).toEqual({ request_id: "one", fingerprint: route.fingerprint });
      expect(localStorage.getItem("vostavo.transcription.v1")).toBe(choice);
    } finally { build.mockRestore(); localStorage.removeItem("vostavo.transcription.v1"); }
  });

  it.each(["legacy", "local", "defer", "online"])("binds lookups, create and both resumes to %s", async choice => {
    const internal = choice !== "legacy";
    localStorage.setItem("vostavo.transcription.v1", choice);
    const build = vi.spyOn(navigation, "INTERNAL_V5", "get").mockReturnValue(internal);
    try {
      fetchMock.mockImplementation(async () => jsonResponse(cloudRoute));
      const client = createApiClient("http://localhost:8771");
      await client.createAssessment(assessment);
      await client.resumeHistory("session", "request", cloudRoute.fingerprint, true);
      await client.resumeAssessment("assessment", "request", cloudRoute.fingerprint, true);
      await client.getSharingRoute();
      await client.getSharingRoute(assessment);
      await client.getResumeSharingRoute("session");
      for (const [, init] of fetchMock.mock.calls) {
        expect(init.headers["X-Vostavo-Audio-Route"]).toBe(!internal ? undefined : choice === "online" ? "online" : "local");
      }
      const bodies = fetchMock.mock.calls.filter(([url]) => /\/assessments$|\/resume$/.test(String(url)));
      expect(bodies.map(([, init]) => JSON.parse(init.body).cached_only)).toEqual(Array(3).fill(internal || undefined));
    } finally { build.mockRestore(); localStorage.removeItem("vostavo.transcription.v1"); }
  });

  it.each(["under_16", "16_17", "under_18", "corrupt"] as const)("blocks every assessment mutation for %s", async age => {
    window.localStorage.setItem("vostavo.setup.age-band.v1", age);
    fetchMock.mockImplementation(async () => jsonResponse(cloudRoute));
    const client = createApiClient("http://localhost:8771");
    const attempts = [
      () => client.createAssessment(assessment),
      () => client.resumeHistory("session", "request", cloudRoute.fingerprint, true),
      () => client.resumeAssessment("assessment", "request", cloudRoute.fingerprint, true),
    ];
    for (const attempt of attempts) {
      await expect(attempt()).rejects.toMatchObject({
        name: AssessmentAgeError.name,
        messageKey: age === "corrupt" ? "age_gate.required" : "age_gate.blocked",
      });
    }
    const postedRoutes = fetchMock.mock.calls.filter(([url, init]) =>
      init?.method === "POST" && (String(url).endsWith("/v1/assessments") || String(url).endsWith("/resume")));
    expect(postedRoutes).toHaveLength(0);
  });

  for (const locale of ["en", "it"] as const) {
    it.each(["disabled local", "storage denied", "choice changed"])(
      `checks the live practice-only mode before sending with %s (${locale})`, async scenario => {
        if (scenario === "storage denied") {
          const storage = window.localStorage;
          vi.stubGlobal("localStorage", {
            removeItem: storage.removeItem.bind(storage), setItem: storage.setItem.bind(storage),
            getItem(key: string) {
              if (key.includes("feedback-mode")) throw new Error("storage denied");
              return storage.getItem(key);
            },
          });
        }
        let practice = scenario !== "choice changed";
        const getFeedbackMode = () => practice ? "chatgpt_handoff" as const : "openrouter" as const;
        const client = createApiClient("http://localhost:8771");
        fetchMock.mockImplementation(async () => jsonResponse(cloudRoute));
        const request = { ...assessment, feedback_language: locale };
        // The screen may have checked an earlier mode before an upload finished.
        if (scenario === "choice changed") {
          expect(getFeedbackMode()).toBe("openrouter");
          await Promise.resolve();
          practice = true;
        }
        for (const attempt of [
          () => client.createAssessment(request, { getFeedbackMode }),
          () => client.resumeHistory("session", "request", cloudRoute.fingerprint, true, getFeedbackMode),
          () => client.resumeAssessment("assessment", "request", cloudRoute.fingerprint, true, getFeedbackMode),
        ]) {
          await expect(attempt()).rejects.toMatchObject({ messageKey: "primary_setup.practice_only_tutor" });
        }
        expect(fetchMock.mock.calls.some(([url]) => /\/assessments$|\/resume$/.test(String(url)))).toBe(false);
      });
  }

  it("keeps an adult's saved practice-only choice at the assessment boundary", async () => {
    window.localStorage.setItem("vostavo.tutor.feedback-mode.v1", "chatgpt_handoff");
    fetchMock.mockImplementation(async () => jsonResponse(cloudRoute));
    const client = createApiClient("http://localhost:8771");
    await expect(client.createAssessment(assessment)).rejects.toMatchObject({
      name: AssessmentAgeError.name, messageKey: "primary_setup.practice_only_tutor",
    });
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/v1/assessments"))).toBe(false);
  });

  it("blocks a minor on a fully local route", async () => {
    window.localStorage.setItem("vostavo.setup.age-band.v1", "under_18");
    const localRoute: SharingRoute = { ...cloudRoute,
      analysis: { provider: "ollama", model: "local", connection_id: "local", host: "localhost", local: true, mode: "" } };
    fetchMock.mockImplementation(async (url: string) => jsonResponse(
      url.endsWith("/v1/assessment-route") ? localRoute : { assessment_id: "local-job", status: "queued" }));
    const client = createApiClient("http://localhost:8771");
    await expect(client.createAssessment({ ...assessment, provider: "ollama", llm_model: "local", cloud_feedback_consent: false }))
      .rejects.toMatchObject({ messageKey: "age_gate.blocked" });
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/v1/assessments"))).toBe(false);
  });

  it("rechecks age after the route lookup before posting an assessment", async () => {
    window.localStorage.setItem("vostavo.setup.age-band.v1", "18_plus");
    window.localStorage.setItem("vostavo.tutor.feedback-mode.v1", "chatgpt_handoff");
    fetchMock.mockImplementation(async () => {
      window.localStorage.setItem("vostavo.setup.age-band.v1", "16_17");
      return jsonResponse(cloudRoute);
    });
    const client = createApiClient("http://localhost:8771");
    await expect(client.createAssessment(assessment)).rejects.toMatchObject({ messageKey: "age_gate.blocked" });
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/v1/assessments"))).toBe(false);
  });

  it("encodes dynamic local-support and runtime path segments", async () => {
    const client = createApiClient("http://localhost:8771");

    await client.downloadSupportBundle("bundle/one two");
    await client.postRuntimeSettingsSetDefault("conn/one two");
    await client.deleteRuntimeSettingsConnection("conn/one two");
    await client.getWhisperModelStatus("large/v3");
    await client.postWhisperModelDownload("large/v3");

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "http://localhost:8771/v1/support-bundles/bundle%2Fone%20two",
      expect.any(Object),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "http://localhost:8771/v1/runtime/settings/connections/conn%2Fone%20two/default",
      expect.any(Object),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      3,
      "http://localhost:8771/v1/runtime/settings/connections/conn%2Fone%20two",
      expect.any(Object),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      4,
      "http://localhost:8771/v1/runtime/whisper-models/large%2Fv3",
      expect.any(Object),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      5,
      "http://localhost:8771/v1/runtime/whisper-models/large%2Fv3/download",
      expect.any(Object),
    );
  });

  it("clears request timeout when an external signal is already aborted", async () => {
    const client = createApiClient("http://localhost:8771");
    const controller = new AbortController();
    controller.abort();
    const clearTimeoutSpy = vi.spyOn(window, "clearTimeout");

    await client.getHealth({ signal: controller.signal, timeoutMs: 1234 });

    expect(clearTimeoutSpy).toHaveBeenCalled();
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8771/v1/health",
      expect.objectContaining({
        signal: expect.objectContaining({ aborted: true }),
      }),
    );
  });
});
