import { stubReadyReadiness } from "./readinessStub";
import type { Page } from "./fixtures";

export const injectDraftBridge = async (page: Page) => page.addInitScript(({ apiBaseUrl }) => {
  const key = "draft-playwright-v1";
  type Entry = { manifest: Record<string, any>; chunks: string[] };
  const read = (): Entry[] => JSON.parse(localStorage.getItem(key) || "[]");
  const write = (entries: Entry[]) => localStorage.setItem(key, JSON.stringify(entries));
  const pending = new Map<string, { draftId: string; revision: number; take: Record<string, any>; chunks: string[]; size: number }>();
  let sequence = 1;
  const id = () => (sequence++).toString(16).padStart(32, "0");
  const encode = (bytes: number[]) => {
    let binary = "";
    for (const byte of bytes) binary += String.fromCharCode(byte);
    return btoa(binary);
  };
  const decode = (value: string) => Array.from(atob(value), char => char.charCodeAt(0));
  const store = {
    list: async () => ({ drafts: read().map(entry => entry.manifest), unreadableIds: [] }),
    recoveryIds: async () => read().map(entry => entry.manifest.draftId),
    saveSetup: async (setup: Record<string, any>, draftId?: string, expectedRevision?: number) => {
      const entries = read();
      const index = entries.findIndex(entry => entry.manifest.draftId === draftId);
      const old = entries[index]?.manifest;
      if (old && old.revision !== expectedRevision) throw Error("Draft changed in another window");
      if (!old && entries.some(entry => entry.manifest.speakerId === setup.speakerId.trim().toLowerCase())) throw Error("A draft already exists for this learner");
      const now = Date.now();
      const manifest = old ? { ...old, setup, revision: old.revision + 1, updatedAt: now }
        : { version: 1, draftId: id(), speakerId: setup.speakerId.trim().toLowerCase(), setup,
          createdAt: now, updatedAt: now, expiresAt: now + 7 * 86400000, revision: 1,
          status: "setup", take: null, submission: null };
      if (index >= 0) entries[index].manifest = manifest; else entries.push({ manifest, chunks: [] });
      write(entries); return manifest;
    },
    replaceSetup: async (setup: Record<string, any>, draftId: string, expectedRevision: number) => {
      const entries = read();
      const entry = entries.find(item => item.manifest.draftId === draftId);
      if (!entry || entry.manifest.revision !== expectedRevision) throw Error("Draft changed or expired");
      if (entry.manifest.speakerId !== setup.speakerId.trim().toLowerCase()) throw Error("Another learner owns this draft");
      const now = Date.now();
      entry.manifest = { ...entry.manifest, setup, revision: expectedRevision + 1, updatedAt: now,
        expiresAt: now + 7 * 86400000, status: "setup", take: null, submission: null };
      entry.chunks = [];
      write(entries);
      return entry.manifest;
    },
    detachRetry: async (draftId: string, expectedRevision: number, parentId: string) => {
      const entries = read();
      const entry = entries.find(item => item.manifest.draftId === draftId);
      if (!entry || entry.manifest.revision !== expectedRevision || entry.manifest.setup.retryOfSessionId !== parentId) throw Error("Draft changed in another window");
      entry.manifest = { ...entry.manifest, revision: expectedRevision + 1,
        setup: { ...entry.manifest.setup, retryOfSessionId: "", retryGoalEligible: false } };
      write(entries); return entry.manifest;
    },
    importLegacyBrief: async (setup: Record<string, any>, createdAt: number) => {
      const manifest = await store.saveSetup(setup);
      const entries = read(); const entry = entries.find(item => item.manifest.draftId === manifest.draftId)!;
      entry.manifest.createdAt = createdAt; entry.manifest.expiresAt = createdAt + 7 * 86400000;
      write(entries); return entry.manifest;
    },
    beginTake: async (draftId: string, revision: number, take: Record<string, any>) => {
      const entry = read().find(item => item.manifest.draftId === draftId);
      if (!entry || entry.manifest.revision !== revision) throw Error("Draft changed or expired");
      const transfer = id(); pending.set(transfer, { draftId, revision, take, chunks: [], size: 0 }); return transfer;
    },
    writeTakeChunk: async (transfer: string, bytes: number[]) => {
      const item = pending.get(transfer)!;
      item.chunks.push(encode(bytes)); item.size += bytes.length; return item.size;
    },
    abortTake: async (transfer: string) => { pending.delete(transfer); },
    abortTakeForDraft: async (draftId: string) => { for (const [transfer, item] of pending) if (item.draftId === draftId) pending.delete(transfer); },
    finishTake: async (transfer: string) => {
      const item = pending.get(transfer)!;
      const entries = read(); const entry = entries.find(value => value.manifest.draftId === item.draftId)!;
      if (item.size !== item.take.size || entry.manifest.revision !== item.revision) throw Error("Draft changed or incomplete");
      entry.manifest = { ...entry.manifest, revision: item.revision + 1, status: "take_ready",
        take: { ...item.take, mediaId: id() }, expiresAt: item.take.captureEndedAt + 7 * 86400000, updatedAt: Date.now() };
      entry.chunks = item.chunks; write(entries); pending.delete(transfer); return entry.manifest;
    },
    loadTakeChunk: async (draftId: string, mediaId: string, index: number) => {
      const entry = read().find(item => item.manifest.draftId === draftId && item.manifest.take?.mediaId === mediaId);
      if (!entry) throw Error("Saved take is damaged");
      return decode(entry.chunks[index]);
    },
    markSubmission: async (draftId: string, revision: number, status: string, submission: Record<string, any>) => {
      const entries = read(); const entry = entries.find(item => item.manifest.draftId === draftId);
      if (!entry || entry.manifest.revision !== revision || !entry.manifest.take) throw Error("Draft changed or expired");
      entry.manifest = { ...entry.manifest, revision: revision + 1, status, submission, updatedAt: Date.now() };
      write(entries); return entry.manifest;
    },
    discard: async (draftId: string) => write(read().filter(entry => entry.manifest.draftId !== draftId)),
    expire: async () => 0,
  };
  (window as any).__VOSTAVO_DESKTOP__ = {
    apiBaseUrl, deploymentMode: "local", launchMode: "packaged",
    packagingSafe: true, authMode: "guest", draftStore: store,
  };
}, { apiBaseUrl: process.env.VOSTAVO_FIXTURE_BACKEND_URL || "http://127.0.0.1:8800" });

export type Requests = { uploads: number; assessments: number; uploadId?: string; assessmentId?: string;
  assessmentBodies?: Record<string, unknown>[];
  assessmentStatus?: "queued" | "completed" | "failed" | "cancelled"; reportId?: string;
  loseUploadResponse?: boolean; loseAssessmentResponse?: boolean };
export const backend = async (page: Page, requests: Requests) => {
  await stubReadyReadiness(page);
  await page.route("**/v1/runtime", route => route.fulfill({ json: { configured: true, provider: "ollama", model: "test",
    base_url: "http://127.0.0.1:11434/v1", requires_api_key: false, has_api_key: false } }));
  await page.route("**/v1/runtime/settings", route => route.fulfill({ json: { ui_locale: "en", whisper_model: "large-v3-turbo", active_connection_id: "", connections: [] } }));
  await page.route("**/v1/diagnostics", route => route.fulfill({ json: { items: [] } }));
  await page.route("**/v1/history", route => route.fulfill({ json: { items: [] } }));
  await page.route("**/v1/history/*", route => route.fulfill({ json: {
    payload: { report: { session_id: requests.reportId || "report-1" } },
  } }));
  await page.route("**/v1/assessment-route", route => route.fulfill({ json: { version: 1, available: true,
    fingerprint: "a".repeat(64), audio: { provider: "local", model: "small", connection_id: "", host: "", local: true, mode: "" },
    analysis: { provider: "ollama", model: "test", connection_id: "", host: "localhost", local: true, mode: "" }, fallback: null } }));
  await page.route("**/v1/uploads/limits", route => route.fulfill({ json: { max_bytes: 100 * 1024 * 1024, available_bytes: 200 * 1024 * 1024 } }));
  await page.route("**/v1/uploads/by-request/*", route => requests.uploadId
    ? route.fulfill({ json: { audio_id: "audio-1" } }) : route.fulfill({ status: 404, json: { detail: "absent" } }));
  await page.route("**/v1/assessments/by-request/*", route => requests.assessmentId
    ? route.fulfill({ json: { assessment_id: "assessment-1", status: requests.assessmentStatus || "queued", report_id: requests.reportId || null } })
    : route.fulfill({ status: 404, json: { detail: "absent" } }));
  await page.route("**/v1/uploads", route => {
    requests.uploads++; requests.uploadId = route.request().headers()["x-upload-request-id"];
    if (requests.loseUploadResponse) { requests.loseUploadResponse = false; return route.abort("failed"); }
    return route.fulfill({ json: { audio_id: "audio-1", stored_path: "/private/audio-1", sha1: "x", original_name: "take.wav" } });
  });
  await page.route("**/v1/assessments", route => {
    requests.assessments++;
    const body = route.request().postDataJSON() as Record<string, unknown>;
    (requests.assessmentBodies ??= []).push(body);
    requests.assessmentId = body.request_id as string;
    if (requests.loseAssessmentResponse) { requests.loseAssessmentResponse = false; return route.abort("failed"); }
    return route.fulfill({ json: { assessment_id: "assessment-1", status: "queued" } });
  });
  await page.route("**/v1/assessments/assessment-1", route => route.fulfill({ json: {
    assessment_id: "assessment-1", status: "queued", phase: "queued", progress: 0,
    error: null, report_path: null, payload: null, summary: null } }));
};
