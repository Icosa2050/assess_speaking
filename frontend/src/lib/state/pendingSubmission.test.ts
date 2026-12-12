import { afterEach, expect, it } from "vitest";
import { clearPendingSubmission, pendingSubmissionKey, readPendingSubmission, writePendingSubmission } from "./pendingSubmission";

afterEach(() => window.localStorage.clear());

it("keeps only opaque, file-bound request identities across reload", () => {
  const key = pendingSubmissionKey("a".repeat(64), "voice.m4a", "Alex", "b".repeat(64), "task A");
  expect(key).not.toContain("Alex");
  expect(key).not.toContain("voice.m4a");
  const pending = { uploadRequestId: "upload-1", audioId: "audio-1", assessmentRequestId: "assessment-1",
    signatureDigest: "c".repeat(64), storedAt: Date.now() };
  writePendingSubmission(key, pending);
  expect(readPendingSubmission(key)).toEqual(pending);
  expect(pendingSubmissionKey("a".repeat(64), "other.m4a", "Alex", "b".repeat(64), "task A")).not.toBe(key);
  expect(pendingSubmissionKey("a".repeat(64), "voice.m4a", "Alex", "b".repeat(64), "task B")).not.toBe(key);
  clearPendingSubmission(key);
  expect(readPendingSubmission(key)).toBeNull();
});

it("drops expired or malformed pending identities", () => {
  const key = pendingSubmissionKey("a".repeat(64), "voice.m4a", "Alex", "b".repeat(64), "task A");
  writePendingSubmission(key, { uploadRequestId: "upload-1", audioId: "", assessmentRequestId: "",
    signatureDigest: "", storedAt: Date.now() - 8 * 86400000 });
  expect(readPendingSubmission(key)).toBeNull();
  window.localStorage.setItem(key, '{"uploadRequestId":"../../wrong"}');
  expect(readPendingSubmission(key)).toBeNull();
});
