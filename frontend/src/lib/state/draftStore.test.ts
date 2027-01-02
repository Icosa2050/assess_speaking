import { createHash, webcrypto } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { DesktopDraftStoreBridge, SavedDraft } from "@/lib/runtime/desktopBridge";
import { buildSessionDraft } from "./sessionDraft";
import { createDraftStoreAdapter, draftStoreErrorKey, DraftStoreError, normalizeTakeMime, withTakeExtension } from "./draftStore";

const ID = "a".repeat(32);
const MEDIA = "b".repeat(32);
const setup = buildSessionDraft({ speakerId: "Alex", themeId: "trip", themeLabel: "Describe a trip", promptText: "Describe a trip." });
const base = (): SavedDraft => ({ version: 1, draftId: ID, speakerId: "alex", setup,
  createdAt: Date.now() - 1000, updatedAt: Date.now(), expiresAt: Date.now() + 86_400_000,
  revision: 1, status: "setup", take: null, submission: null });

const bridge = (): DesktopDraftStoreBridge => ({
  list: vi.fn().mockResolvedValue({ drafts: [], unreadableIds: [] }),
  recoveryIds: vi.fn().mockResolvedValue([]),
  saveSetup: vi.fn().mockResolvedValue(base()),
  replaceSetup: vi.fn().mockResolvedValue(base()),
  importLegacyBrief: vi.fn().mockResolvedValue(base()),
  beginTake: vi.fn().mockResolvedValue("c".repeat(32)),
  writeTakeChunk: vi.fn().mockResolvedValue(0),
  abortTake: vi.fn().mockResolvedValue(undefined),
  abortTakeForDraft: vi.fn().mockResolvedValue(undefined),
  finishTake: vi.fn().mockResolvedValue(base()),
  loadTakeChunk: vi.fn().mockResolvedValue([]),
  markSubmission: vi.fn().mockResolvedValue(base()),
  discard: vi.fn().mockResolvedValue(undefined),
  expire: vi.fn().mockResolvedValue(0),
});

describe("take MIME normalization", () => {
  it.each([
    ["sample.wave", "audio/wav", "wav"], ["sample.oga", "application/ogg", "ogg"],
    ["speech", "audio/mpeg", "mp3"], ["wrong.mp3", "audio/wav", "wav"],
    ["recording.m4a", "audio/mp4;codecs=mp4a", "m4a"], ["recording.webm", "audio/webm", "webm"],
    ["sample.caf", "audio/wav", "caf"],
  ])("uses a supported extension for %s without masking CAF", (name, type, ext) => {
    const file = new File(["audio"], name, { type, lastModified: 123 });
    const normalized = withTakeExtension(file);
    expect(normalized.name).toMatch(new RegExp("\\." + ext + "$"));
    expect(normalized.size).toBe(file.size);
    expect(normalized.lastModified).toBe(file.lastModified);
  });
  it("distinguishes a changed draft from a storage failure", () => {
    expect(draftStoreErrorKey("conflict")).toBe("draft.changed_elsewhere");
  });
  it.each([
    ["take.m4a", "audio/x-m4a", "audio/mp4"], ["take.mp4", "video/mp4", "audio/mp4"],
    ["take.aac", "audio/aac", "audio/aac"], ["take.wav", "audio/x-wav", "audio/wav"],
    ["take.aif", "audio/x-aiff", "audio/aiff"], ["take.aiff", "audio/x-aiff", "audio/aiff"],
    ["take.mp3", "audio/mpeg", "audio/mpeg"], ["take.ogg", "audio/ogg", "audio/ogg"],
    ["take.opus", "audio/ogg", "audio/ogg"], ["take.webm", "video/webm", "audio/webm"],
    ["take.flac", "audio/flac", "audio/flac"],
    ["recording.m4a", ' AUDIO/MP4 ; codecs="mp4a.40.2" ', "audio/mp4"],
    ["recording.webm", ' Audio/WebM ; codecs="opus" ', "audio/webm"],
    ["take.m4a", "audio/m4a", "audio/mp4"], ["take.wav", "audio/vnd.wave", "audio/wav"],
    ["take.wav", "audio/wave", "audio/wav"], ["take.flac", "audio/x-flac", "audio/flac"],
    ["take.aac", "audio/x-aac", "audio/aac"], ["take.mp3", "audio/mp3", "audio/mpeg"],
    ["take.ogg", "application/ogg", "audio/ogg"],
    ["take.m4a", "", "audio/mp4"], ["take.wav", "application/octet-stream", "audio/wav"],
    ["take.caf", "", "audio/x-caf"], ["take.caf", "audio/x-caf", "audio/x-caf"],
    ["take.xyz", "audio/unknown", ""],
  ])("%s reported as %s becomes %s", (name, type, canonical) => {
    expect(normalizeTakeMime(type, name)).toBe(canonical);
  });
});

describe("desktop draft adapter", () => {
  beforeEach(() => vi.stubGlobal("crypto", webcrypto));
  afterEach(() => vi.unstubAllGlobals());

  it("clamps a recording timestamp when its draft was created after capture", async () => {
    const fake = bridge();
    const file = new File(["audio"], "take.m4a", { type: "audio/x-m4a", lastModified: Date.now() - 10_000 });
    const lateDraft = { ...base(), createdAt: Date.now() - 1_000 };
    const digest = createHash("sha256").update("audio").digest("hex");
    vi.mocked(fake.beginTake).mockImplementation(async (_id, _revision, take) => {
      if (take.captureEndedAt < lateDraft.createdAt) throw new Error("Invalid take capture time");
      return "c".repeat(32);
    });
    vi.mocked(fake.writeTakeChunk).mockResolvedValue(file.size);
    vi.mocked(fake.finishTake).mockResolvedValue({ ...lateDraft, revision: 2, status: "take_ready",
      take: { mediaId: MEDIA, originalFilename: file.name, mime: "audio/mp4", size: file.size,
        sha256: digest, durationSec: 40, captureEndedAt: lateDraft.createdAt, inputMethod: "record" } });
    await expect(createDraftStoreAdapter(fake).saveTake(lateDraft, file, 40, "record")).resolves.toMatchObject({ status: "take_ready" });
    expect(vi.mocked(fake.beginTake).mock.calls[0][2].captureEndedAt).toBe(lateDraft.createdAt);
  });

  it("uses bounded writes and returns success only after finishTake commits", async () => {
    const fake = bridge();
    const bytes = new Uint8Array(300_000).fill(7);
    const file = new File([bytes], "take.webm", { type: "audio/webm" });
    const digest = createHash("sha256").update(bytes).digest("hex");
    const saved = { ...base(), revision: 2, status: "take_ready" as const,
      take: { mediaId: MEDIA, originalFilename: file.name, mime: file.type, size: file.size,
        sha256: digest, durationSec: 8, captureEndedAt: Date.now(), inputMethod: "record" as const } };
    vi.mocked(fake.writeTakeChunk).mockImplementation(async (_id, part) => part.length === 262144 ? 262144 : 300000);
    let finish: (value: SavedDraft) => void = () => undefined;
    vi.mocked(fake.finishTake).mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const progress = vi.fn();
    let settled = false;
    const promise = createDraftStoreAdapter(fake).saveTake(base(), file, 8, "record", progress).then(value => { settled = true; return value; });
    await vi.waitFor(() => expect(fake.finishTake).toHaveBeenCalledOnce());
    expect(settled).toBe(false);
    expect(vi.mocked(fake.writeTakeChunk).mock.calls.map(call => call[1].length)).toEqual([262144, 37856]);
    finish(saved);
    expect(await promise).toEqual(saved);
    expect(progress).toHaveBeenLastCalledWith(100);
    expect(fake.abortTake).not.toHaveBeenCalled();
  });

  it("aborts a partial transfer and leaves the previous revision intact", async () => {
    const fake = bridge();
    vi.mocked(fake.writeTakeChunk).mockRejectedValue(new Error("disk full"));
    await expect(createDraftStoreAdapter(fake).saveTake(base(), new File(["audio"], "take.webm", { type: "audio/webm" }), 8, "record"))
      .rejects.toMatchObject({ kind: "storage" });
    expect(fake.abortTake).toHaveBeenCalledWith("c".repeat(32));
    expect(fake.finishTake).not.toHaveBeenCalled();
  });

  it("syncs and verifies a take that published before finish reported an uncertain result", async () => {
    const fake = bridge();
    const file = new File(["audio"], "take.webm", { type: "audio/webm" });
    const digest = createHash("sha256").update("audio").digest("hex");
    const published: SavedDraft = { ...base(), revision: 2, status: "take_ready",
      take: { mediaId: MEDIA, originalFilename: file.name, mime: file.type, size: file.size,
        sha256: digest, durationSec: 8, captureEndedAt: Date.now(), inputMethod: "record" } };
    vi.mocked(fake.writeTakeChunk).mockResolvedValue(file.size);
    vi.mocked(fake.finishTake).mockRejectedValue(new Error("Could not sync draft directory; save may have changed, refresh before retrying"));
    vi.mocked(fake.list).mockResolvedValue({ drafts: [published], unreadableIds: [] });
    expect(await createDraftStoreAdapter(fake).saveTake(base(), file, 8, "record")).toEqual(published);
    expect(fake.expire).toHaveBeenCalledOnce();
    vi.mocked(fake.expire).mockRejectedValue(new Error("Disk unavailable"));
    await expect(createDraftStoreAdapter(fake).saveTake(base(), file, 8, "record")).rejects.toMatchObject({ kind: "uncertain" });
  });

  it("reconciles uncertain first setup and replacement only when the exact attempt published", async () => {
    const fake = bridge();
    const uncertain = new Error("Could not sync draft directory; save may have changed, refresh before retrying");
    vi.mocked(fake.saveSetup).mockRejectedValue(uncertain);
    const publishedSetup = base();
    vi.mocked(fake.list).mockResolvedValue({ drafts: [publishedSetup], unreadableIds: [] });
    expect(await createDraftStoreAdapter(fake).saveSetup(setup)).toEqual(publishedSetup);
    expect(fake.expire).toHaveBeenCalledOnce();
    const previous = { ...base(), revision: 2, status: "take_ready" as const,
      take: { mediaId: MEDIA, originalFilename: "take.wav", mime: "audio/wav", size: 5,
        sha256: "a".repeat(64), durationSec: 8, captureEndedAt: Date.now(), inputMethod: "upload" as const } };
    const next = buildSessionDraft({ ...setup, sessionId: "next-attempt", promptText: "A new prompt" });
    const published = { ...base(), setup: next, revision: 3 };
    fake.replaceSetup = vi.fn().mockRejectedValue(uncertain);
    vi.mocked(fake.list).mockResolvedValue({ drafts: [published], unreadableIds: [] });
    expect(await createDraftStoreAdapter(fake).replaceSetup(next, previous)).toEqual(published);
    vi.mocked(fake.list).mockResolvedValue({ drafts: [base()], unreadableIds: [] });
    await expect(createDraftStoreAdapter(fake).replaceSetup(next, previous)).rejects.toMatchObject({ kind: "uncertain" });
  });

  it("accepts backend audio formats and rejects formats the local store cannot represent", async () => {
    const fake = bridge();
    for (const file of [new File(["a"], "take.flac", { type: "audio/flac" }), new File(["a"], "take.m4a")]) {
      vi.mocked(fake.writeTakeChunk).mockResolvedValue(file.size);
      const digest = createHash("sha256").update("a").digest("hex");
      vi.mocked(fake.finishTake).mockResolvedValue({ ...base(), revision: 2, status: "take_ready",
        take: { mediaId: MEDIA, originalFilename: file.name, mime: file.name.endsWith(".m4a") ? "audio/mp4" : "audio/flac",
          size: file.size, sha256: digest, durationSec: 8, captureEndedAt: Date.now(), inputMethod: "upload" } });
      await createDraftStoreAdapter(fake).saveTake(base(), file, 8, "upload");
    }
    expect(vi.mocked(fake.beginTake).mock.calls.map(call => call[2].mime)).toEqual(["audio/flac", "audio/mp4"]);
    await expect(createDraftStoreAdapter(fake).saveTake(base(), new File(["a"], "take.xyz", { type: "audio/unknown" }), 8, "upload"))
      .rejects.toMatchObject({ kind: "format" });
    expect(fake.beginTake).toHaveBeenCalledTimes(2);
  });

  it("canonicalizes common picker MIME aliases before native storage", async () => {
    const fake = bridge();
    const cases = [
      ["take.mp3", "audio/mp3", "audio/mpeg"], ["take.wav", "audio/wave", "audio/wav"],
      ["take.ogg", "application/ogg", "audio/ogg"], ["take.webm", "video/webm", "audio/webm"],
    ] as const;
    for (const [name, reported, savedMime] of cases) {
      const file = new File(["audio"], name, { type: reported });
      const digest = createHash("sha256").update("audio").digest("hex");
      vi.mocked(fake.writeTakeChunk).mockResolvedValue(file.size);
      vi.mocked(fake.finishTake).mockResolvedValue({ ...base(), revision: 2, status: "take_ready",
        take: { mediaId: MEDIA, originalFilename: name, mime: savedMime, size: file.size,
          sha256: digest, durationSec: 8, captureEndedAt: Date.now(), inputMethod: "upload" } });
      await createDraftStoreAdapter(fake).saveTake(base(), file, 8, "upload");
    }
    expect(vi.mocked(fake.beginTake).mock.calls.map(call => call[2].mime)).toEqual(cases.map(item => item[2]));
    vi.mocked(fake.beginTake).mockRejectedValue(new Error("Invalid take metadata"));
    await expect(createDraftStoreAdapter(fake).saveTake(base(), new File(["a"], "take.mp3", { type: "audio/mp3" }), 8, "upload"))
      .rejects.toMatchObject({ kind: "format" });
  });

  it("reports unsupported CAF separately before starting native storage", async () => {
    const fake = bridge();
    await expect(createDraftStoreAdapter(fake).saveTake(base(), new File(["audio"], "take.caf"), 8, "upload"))
      .rejects.toMatchObject({ kind: "format_caf" });
    expect(fake.beginTake).not.toHaveBeenCalled();
  });

  it("rejects filenames over the native UTF-8 byte limit before starting a transfer", async () => {
    const fake = bridge();
    const name = `${"é".repeat(130)}.wav`;
    expect(name.length).toBeLessThan(256);
    await expect(createDraftStoreAdapter(fake).saveTake(base(), new File(["audio"], name, { type: "audio/wav" }), 8, "upload"))
      .rejects.toMatchObject({ kind: "format" });
    expect(fake.beginTake).not.toHaveBeenCalled();
    const malformed: SavedDraft = { ...base(), revision: 2, status: "take_ready",
      take: { mediaId: MEDIA, originalFilename: name, mime: "audio/wav", size: 5,
        sha256: "a".repeat(64), durationSec: 8, captureEndedAt: Date.now(), inputMethod: "upload" } };
    vi.mocked(fake.list).mockResolvedValue({ drafts: [malformed], unreadableIds: [] });
    expect((await createDraftStoreAdapter(fake).list()).unreadableIds).toContain(ID);
  });

  it("stores the file capture time even when local saving happens later", async () => {
    const fake = bridge();
    const capturedAt = Date.now() - 60_000;
    const existingDraft = { ...base(), createdAt: capturedAt - 1_000 };
    const file = new File(["audio"], "take.webm", { type: "audio/webm", lastModified: capturedAt });
    const digest = createHash("sha256").update("audio").digest("hex");
    vi.mocked(fake.writeTakeChunk).mockResolvedValue(file.size);
    vi.mocked(fake.finishTake).mockResolvedValue({ ...existingDraft, revision: 2, status: "take_ready",
      take: { mediaId: MEDIA, originalFilename: file.name, mime: file.type, size: file.size,
        sha256: digest, durationSec: 8, captureEndedAt: capturedAt, inputMethod: "record" } });
    await createDraftStoreAdapter(fake).saveTake(existingDraft, file, 8, "record");
    expect(vi.mocked(fake.beginTake).mock.calls[0][2].captureEndedAt).toBe(capturedAt);
  });

  it("timestamps an imported file when it is saved so an older source file remains valid", async () => {
    const fake = bridge();
    const file = new File(["audio"], "take.wav", { type: "audio/wav", lastModified: base().createdAt - 60_000 });
    const digest = createHash("sha256").update("audio").digest("hex");
    vi.mocked(fake.writeTakeChunk).mockResolvedValue(file.size);
    vi.mocked(fake.finishTake).mockResolvedValue({ ...base(), revision: 2, status: "take_ready",
      take: { mediaId: MEDIA, originalFilename: file.name, mime: file.type, size: file.size,
        sha256: digest, durationSec: 8, captureEndedAt: Date.now(), inputMethod: "upload" } });
    const startedSaving = Date.now();
    await createDraftStoreAdapter(fake).saveTake(base(), file, 8, "upload");
    const savedAt = vi.mocked(fake.beginTake).mock.calls[0][2].captureEndedAt;
    expect(savedAt).toBeGreaterThanOrEqual(startedSaving);
    expect(savedAt).not.toBe(file.lastModified);
  });

  it("distinguishes a full disk from other file creation failures", async () => {
    const fake = bridge();
    const adapter = createDraftStoreAdapter(fake);
    vi.mocked(fake.saveSetup).mockRejectedValueOnce("draft_disk_full").mockRejectedValueOnce("Could not create private draft file");
    await expect(adapter.saveSetup(setup)).rejects.toMatchObject({ kind: "disk_full" });
    await expect(adapter.saveSetup(setup)).rejects.toMatchObject({ kind: "storage" });
  });

  it("classifies draft caps and refuses malformed take metadata before loading", async () => {
    const fake = bridge();
    vi.mocked(fake.saveSetup).mockRejectedValue(new Error("Three learner drafts are already saved"));
    await expect(createDraftStoreAdapter(fake).saveSetup(setup)).rejects.toMatchObject({ kind: "limit" });
    vi.mocked(fake.saveSetup).mockRejectedValue(new Error("Resolve unreadable drafts before creating another"));
    await expect(createDraftStoreAdapter(fake).saveSetup(setup)).rejects.toMatchObject({ kind: "limit" });
    const malformed: SavedDraft = { ...base(), revision: 2, status: "take_ready",
      take: { mediaId: MEDIA, originalFilename: "../take.wav", mime: "audio/wav", size: 5,
        sha256: "a".repeat(64), durationSec: 8, captureEndedAt: Date.now(), inputMethod: "upload" } };
    vi.mocked(fake.list).mockResolvedValue({ drafts: [malformed], unreadableIds: [] });
    expect((await createDraftStoreAdapter(fake).list()).unreadableIds).toContain(ID);
    await expect(createDraftStoreAdapter(fake).loadTake(malformed)).rejects.toMatchObject({ kind: "unreadable" });
    expect(fake.loadTakeChunk).not.toHaveBeenCalled();
  });

  it.each([
    "Saved draft failed authentication", "Saved take failed integrity check", "Saved take is unavailable",
    "Draft file is unsafe", "Saved take changed during verification", "Saved take has an invalid chunk",
  ])("classifies permanent media failure as unreadable: %s", async (message) => {
    const fake = bridge();
    const saved: SavedDraft = { ...base(), revision: 2, status: "take_ready",
      take: { mediaId: MEDIA, originalFilename: "take.webm", mime: "audio/webm", size: 5,
        sha256: "a".repeat(64), durationSec: 8, captureEndedAt: Date.now(), inputMethod: "record" } };
    vi.mocked(fake.loadTakeChunk).mockRejectedValue(new Error(message));
    await expect(createDraftStoreAdapter(fake).loadTake(saved)).rejects.toMatchObject({ kind: "unreadable" });
  });

  it("reports a revision conflict without writing a take", async () => {
    const fake = bridge();
    vi.mocked(fake.beginTake).mockRejectedValue(new Error("Draft changed in another window"));
    await expect(createDraftStoreAdapter(fake).saveTake(base(), new File(["audio"], "take.webm", { type: "audio/webm" }), 8, "record"))
      .rejects.toMatchObject({ kind: "conflict" });
    expect(fake.writeTakeChunk).not.toHaveBeenCalled();
  });

  it("lists unreadable entries, discards expired drafts, and aborts abandoned transfers", async () => {
    const fake = bridge();
    const expired = { ...base(), draftId: "d".repeat(32), expiresAt: Date.now() - 1 };
    vi.mocked(fake.list).mockResolvedValue({ drafts: [base(), expired], unreadableIds: ["e".repeat(32)] });
    const adapter = createDraftStoreAdapter(fake);
    const listed = await adapter.list();
    expect(listed.drafts).toHaveLength(1);
    expect(listed.unreadableIds).toEqual(["e".repeat(32)]);
    expect(fake.discard).toHaveBeenCalledWith(expired.draftId);
    await adapter.abortAbandoned(listed);
    expect(fake.abortTakeForDraft).toHaveBeenCalledWith(ID);
    expect(fake.abortTakeForDraft).toHaveBeenCalledWith("e".repeat(32));
  });

  it("fails closed when Keychain or storage is unavailable, while opaque IDs remain discardable", async () => {
    const fake = bridge();
    vi.mocked(fake.list).mockRejectedValue(new Error("Mac Keychain is unavailable"));
    vi.mocked(fake.recoveryIds).mockResolvedValue([ID]);
    const adapter = createDraftStoreAdapter(fake);
    await expect(adapter.list()).rejects.toMatchObject({ kind: "keychain" } satisfies Partial<DraftStoreError>);
    expect(await adapter.recoveryIds()).toEqual([ID]);
    await adapter.discard(ID);
    expect(fake.discard).toHaveBeenCalledWith(ID);
    vi.mocked(fake.list).mockRejectedValue(new Error("Disk unavailable"));
    await expect(adapter.list()).rejects.toMatchObject({ kind: "storage" });
    vi.mocked(fake.list).mockRejectedValue(new Error("Saved take cannot be opened on this Mac"));
    await expect(adapter.list()).rejects.toMatchObject({ kind: "lost_key" });
  });

  it("has a clear unsupported browser path", async () => {
    const adapter = createDraftStoreAdapter(undefined);
    expect(adapter.supported).toBe(false);
    expect(await adapter.list()).toEqual({ drafts: [], unreadableIds: [] });
    await expect(adapter.saveSetup(setup)).rejects.toMatchObject({ kind: "unsupported" });
  });
});
