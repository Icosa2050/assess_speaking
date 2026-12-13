import { Sha256Stream } from "./sha256Stream";

const PREFIX = "vostavo.pending-submission.v1.";
const MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000;
const requestId = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9_-]{1,128}$/.test(value);
const digest = (value: unknown): value is string => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);

export type PendingSubmission = {
  uploadRequestId: string;
  audioId: string;
  assessmentRequestId: string;
  signatureDigest: string;
  storedAt: number;
};

export const digestText = (value: string): string => new Sha256Stream().update(new TextEncoder().encode(value)).hex();

export const pendingSubmissionKey = (fileDigest: string, filename: string, speakerId: string, fingerprint: string, taskIdentity: string): string =>
  PREFIX + digestText([fileDigest, filename, speakerId.trim().toLowerCase(), fingerprint, taskIdentity].join("\0"));

export const readPendingSubmission = (key: string): PendingSubmission | null => {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return null;
    const value = JSON.parse(raw) as PendingSubmission;
    if (!requestId(value.uploadRequestId) || (value.audioId !== "" && !requestId(value.audioId)) ||
        (value.assessmentRequestId !== "" && !requestId(value.assessmentRequestId)) ||
        (value.signatureDigest !== "" && !digest(value.signatureDigest)) ||
        !Number.isFinite(value.storedAt) || value.storedAt > Date.now() || Date.now() - value.storedAt > MAX_AGE_MS) {
      window.localStorage.removeItem(key);
      return null;
    }
    return value;
  } catch { return null; }
};

export const writePendingSubmission = (key: string, value: PendingSubmission): void => {
  window.localStorage.setItem(key, JSON.stringify(value));
};

export const clearPendingSubmission = (key: string): void => {
  try { window.localStorage.removeItem(key); } catch { /* Expiry handles a failed cleanup. */ }
};
