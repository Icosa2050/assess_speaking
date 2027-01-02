import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { StatusBanner } from "@/components/ui/StatusBanner";
import { createTranslator } from "@/lib/i18n";
import { INTERNAL_V5 } from "@/lib/navigation";
import { apiClient, ApiClientError } from "@/lib/api/client";
import type { AssessmentRequestLookupResponse, JobStatus } from "@/lib/api/types";
import type { DraftSubmission, SavedDraft } from "@/lib/runtime/desktopBridge";
import { tutorMayBillFromReceipt } from "@/lib/setup/sharing";
import { useAppStore, useAppStoreApi } from "./appStore";
import { createDraftStoreAdapter, draftStoreErrorKey, DraftStoreError, normalizedLearner, sameDraftAttempt, type DraftStoreAdapter } from "./draftStore";
import { clearRetryDraft, readLegacyRetryBrief, readRetryDraft } from "./retryBriefStorage";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { readDesktopRuntimeBridge } from "@/lib/runtime/desktopBridge";
import { forgetRetryMarkers, hasFreshRetryParent, hasRestoredRetryParent } from "@/lib/rehearsal/draftConflicts";
import type { SessionDraft } from "./sessionDraft";

type LegacyBrief = NonNullable<ReturnType<typeof readLegacyRetryBrief>>;
type BootResult = { drafts: SavedDraft[]; unreadableIds: string[]; legacy: LegacyBrief | null; error: DraftStoreError | null };
const BOOT_TIMEOUT_MS = 15_000;
const withinBootDeadline = async <T,>(work: () => Promise<T>, deadline: number): Promise<T> => {
  const remaining = deadline - Date.now();
  if (remaining <= 0) throw new Error("Draft recovery timed out");
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      work(),
      new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error("Draft recovery timed out")), remaining); }),
    ]);
  } finally { if (timer) clearTimeout(timer); }
};
const cancelledLastPhase = async (assessmentId: string): Promise<string | undefined> => {
  const abort = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const status = await Promise.race([
      apiClient.getAssessmentStatus(assessmentId, { signal: abort.signal }),
      new Promise<null>(resolve => { timer = setTimeout(() => { abort.abort(); resolve(null); }, 1500); }),
    ]);
    return status?.status === "cancelled" && typeof status.last_phase === "string" ? status.last_phase : undefined;
  } catch { return undefined; }
  finally { if (timer) clearTimeout(timer); }
};
const verifyCompletedReport = async (entry: SavedDraft, found: AssessmentRequestLookupResponse, expectedReportId?: string): Promise<void> => {
  if (found.status !== "completed" || !found.report_id ||
      (entry.submission?.assessmentId && entry.submission.assessmentId !== found.assessment_id) ||
      (expectedReportId && expectedReportId !== found.report_id)) {
    throw new Error("Completed assessment identity does not match the saved take");
  }
  const detail = await apiClient.getHistoryDetail(found.report_id).catch(() => {
    throw new Error("Completed assessment report is unavailable");
  });
  const report = detail.payload.report as { session_id?: string } | undefined;
  if (report?.session_id !== found.report_id) throw new Error("Completed assessment report is unavailable");
};
type RecoveryContext = {
  supported: boolean;
  browserOnly: boolean;
  active: SavedDraft | null;
  drafts: SavedDraft[];
  hasStoredEntries: boolean;
  hasUnsentTake: boolean;
  recoveredFile: File | null;
  error: DraftStoreError | null;
  retryParentCheckPending: boolean;
  saveSetup: (setup: SessionDraft) => Promise<SavedDraft | null>;
  replaceSetup: (setup: SessionDraft, previous: SavedDraft) => Promise<SavedDraft>;
  saveTake: (setup: SessionDraft, file: File, duration: number, method: "record" | "upload", progress: (percent: number) => void) => Promise<SavedDraft>;
  markSubmission: (target: SavedDraft, status: SavedDraft["status"], submission: DraftSubmission) => Promise<SavedDraft>;
  prepareNewAttempt: (speakerId: string) => Promise<boolean>;
  discardActive: (retiredId?: string) => Promise<void>;
  discardDraft: (id: string) => Promise<boolean>;
  leaveActive: () => void;
  clearError: () => void;
  clearRecoveredFile: () => void;
  reloadActiveTake: () => Promise<void>;
  findLearner: (speakerId: string) => SavedDraft | undefined;
  manageDrafts: () => void;
  reconcileActiveRetryParent: () => Promise<void>;
};

const defaultContext: RecoveryContext = {
  supported: false, browserOnly: true, active: null, drafts: [], hasStoredEntries: false, hasUnsentTake: false, recoveredFile: null, error: null, retryParentCheckPending: false,
  saveSetup: async () => null,
  replaceSetup: async () => { throw new Error("Local draft storage is unavailable"); },
  saveTake: async () => { throw new Error("Local draft storage is unavailable"); },
  markSubmission: async () => { throw new DraftStoreError("unsupported", "Local draft storage is unavailable"); },
  prepareNewAttempt: async () => true,
  discardActive: async () => undefined,
  discardDraft: async () => true,
  leaveActive: () => undefined,
  clearError: () => undefined,
  clearRecoveredFile: () => undefined,
  reloadActiveTake: async () => undefined,
  findLearner: () => undefined,
  manageDrafts: () => undefined,
  reconcileActiveRetryParent: async () => undefined,
};
const Context = createContext<RecoveryContext>(defaultContext);
export const useDraftRecovery = (): RecoveryContext => useContext(Context);

export const DraftRecoveryProvider = ({ children, adapter = createDraftStoreAdapter() }: { children: ReactNode; adapter?: DraftStoreAdapter }) => {
  const stableAdapter = useRef(adapter).current;
  adapter = stableAdapter;
  const appStore = useAppStoreApi();
  const navigate = useNavigate();
  const location = useLocation();
  const locale = useAppStore(state => state.preferences.uiLocale);
  const applySetup = useAppStore(state => state.applySetup);
  const clearRecording = useAppStore(state => state.clearRecording);
  const currentSetup = useAppStore(state => state.draft);
  const assessmentState = useAppStore(state => state.recording.assessmentState);
  const completedReportId = useAppStore(state => state.review.reportId);
  const translate = useMemo(() => createTranslator(locale), [locale]);
  const [booted, setBooted] = useState(!adapter.supported);
  const [choosing, setChoosing] = useState(false);
  const [managing, setManaging] = useState(false);
  const [drafts, setDrafts] = useState<SavedDraft[]>([]);
  const [foregroundRequest, setForegroundRequest] = useState<string>();
  const [receiptStatuses, setReceiptStatuses] = useState<Record<string, JobStatus>>({});
  const receiptStatusesRef = useRef<Record<string, JobStatus>>({});
  const bootReconciled = useRef(false);
  const draftsRef = useRef<SavedDraft[]>([]);
  const [unreadableIds, setUnreadableIds] = useState<string[]>([]);
  const [active, setActive] = useState<SavedDraft | null>(null);
  const activeRef = useRef<SavedDraft | null>(null);
  const [recoveredFile, setRecoveredFile] = useState<File | null>(null);
  const [legacy, setLegacy] = useState<LegacyBrief | null>(null);
  const [error, setError] = useState<DraftStoreError | null>(null);
  const [deviceOnlyUnavailable, setDeviceOnlyUnavailable] = useState(false);
  const [historyPendingId, setHistoryPendingId] = useState<string | null>(null);
  const [confirmDiscard, setConfirmDiscard] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [completionCleanupRetry, setCompletionCleanupRetry] = useState(0);
  const heading = useRef<HTMLHeadingElement>(null);
  const serial = useRef<Promise<unknown>>(Promise.resolve());
  const bootRun = useRef<Promise<BootResult> | null>(null);
  const confirmedReplacement = useRef<string | null>(null);
  const completionCleanupId = useRef<string | null>(null);
  const setCurrent = (value: SavedDraft | null) => { activeRef.current = value; setActive(value); };
  const enqueue = <T,>(work: () => Promise<T>): Promise<T> => {
    const result = serial.current.then(work, work);
    serial.current = result.catch(() => undefined);
    return result;
  };
  const recordReceiptStatus = (draftId: string, status: JobStatus) => {
    receiptStatusesRef.current = { ...receiptStatusesRef.current, [draftId]: status };
    setReceiptStatuses(receiptStatusesRef.current);
  };
  const replaceListing = (saved: SavedDraft) => {
    const previous = draftsRef.current.find(entry => entry.draftId === saved.draftId);
    if (previous?.submission?.assessmentRequestId !== saved.submission?.assessmentRequestId) {
      const next = { ...receiptStatusesRef.current };
      delete next[saved.draftId];
      receiptStatusesRef.current = next;
      setReceiptStatuses(next);
    }
    draftsRef.current = [saved, ...draftsRef.current.filter(d => d.draftId !== saved.draftId)];
    setDrafts(draftsRef.current);
  };
  const replacementWouldReleasePendingTake = (previous: SavedDraft | undefined): boolean => {
    if (!previous?.take) return false;
    const state = appStore.getState();
    return sameDraftAttempt(previous, state.draft) &&
      ["queued", "running", "uncertain"].includes(state.recording.assessmentState);
  };

  // A published take owns its ID even if the native setup manifest lingers.
  // Keep the cleanup work separate from the resumable drafts.
  const pendingCleanup = useRef(new Map<string, string>());
  const cleanupSetup = async (speaker: string, id: string, deadline = Date.now() + BOOT_TIMEOUT_MS) => {
    pendingCleanup.current.set(speaker, id);
    try {
      await withinBootDeadline(() => adapter.discard(id), deadline);
      pendingCleanup.current.delete(speaker);
      return true;
    } catch { return false; }
  };
  const loadBoot = async (): Promise<BootResult> => {
      const deadline = Date.now() + BOOT_TIMEOUT_MS;
      try {
        const listing = await withinBootDeadline(() => adapter.list(), deadline);
        let cleanupError: DraftStoreError | null = null;
        try { await withinBootDeadline(() => adapter.abortAbandoned(listing), deadline); }
        catch (error) { cleanupError = error as DraftStoreError; }
        // An interrupted save can leave the setup behind after its audio is durable.
        if (INTERNAL_V5) {
          for (const draft of listing.drafts) {
            if (draft.take) continue;
            const retired = pendingCleanup.current.get(draft.speakerId) === draft.draftId;
            const saved = retired ? null : await withinBootDeadline(() => apiClient.verifiedTake(draft.draftId), deadline).catch(() => null);
            if (retired || (saved?.id === draft.draftId && !saved.unavailable && saved.context?.setup.sessionId === draft.setup.sessionId)) {
              await cleanupSetup(draft.speakerId, draft.draftId, deadline);
              listing.drafts = listing.drafts.filter(entry => entry !== draft);
            }
          }
        }
        const brief = readLegacyRetryBrief();
        if (brief && !listing.drafts.some(item => item.speakerId === normalizedLearner(brief.draft.speakerId)) && !listing.unreadableIds.length) {
          try {
            const imported = await withinBootDeadline(() => adapter.importLegacyBrief(brief.draft, brief.createdAt), deadline);
            clearRetryDraft();
            return { drafts: [imported, ...listing.drafts], unreadableIds: listing.unreadableIds, legacy: null, error: cleanupError };
          } catch (importError) {
            return { ...listing, legacy: brief, error: importError as DraftStoreError };
          }
        }
        return { ...listing, legacy: brief, error: cleanupError };
      } catch (bootError) {
        if (["lost_key", "device_only_unavailable"].includes((bootError as DraftStoreError).kind)) {
          try { return { drafts: [], unreadableIds: await withinBootDeadline(() => adapter.recoveryIds(), deadline), legacy: readLegacyRetryBrief(), error: bootError as DraftStoreError }; }
          catch { /* Keep the original key-loss error visible without offering unverifiable IDs. */ }
        }
        return { drafts: [], unreadableIds: [], legacy: readLegacyRetryBrief(), error: bootError as DraftStoreError };
      }
  };
  const applyBoot = (result: BootResult) => {
    draftsRef.current = result.drafts;
    setDrafts(result.drafts); setUnreadableIds(result.unreadableIds);
    setLegacy(result.legacy); setError(result.error);
    setDeviceOnlyUnavailable(result.error?.kind === "device_only_unavailable");
    setBooted(true);
    setChoosing(Boolean(result.drafts.length || result.unreadableIds.length || result.legacy || result.error));
  };
  useEffect(() => {
    if (!adapter.supported) return;
    bootRun.current ??= loadBoot();
    let cancelled = false;
    void bootRun.current.then(result => {
      if (cancelled) return;
      applyBoot(result);
    });
    return () => { cancelled = true; };
  }, [adapter]);
  const retryBoot = () => {
    if (busy) return;
    setBusy(true);
    bootRun.current = loadBoot();
    void bootRun.current.then(result => {
      applyBoot(result);
      completionCleanupId.current = null;
      setCompletionCleanupRetry(value => value + 1);
      setBusy(false);
    });
  };

  useEffect(() => { if (booted && choosing) heading.current?.focus(); }, [booted, choosing, drafts.length, unreadableIds.length]);

  const saveSetup = (setup: SessionDraft): Promise<SavedDraft | null> => enqueue(async () => {
    if (!adapter.supported || deviceOnlyUnavailable) return null;
    const speaker = normalizedLearner(setup.speakerId);
    const retired = pendingCleanup.current.get(speaker);
    if (retired && !await cleanupSetup(speaker, retired)) {
      setError(new DraftStoreError("storage", "Draft cleanup pending"));
      return null; // Speak can still capture with a fresh in-memory ID.
    }
    const activeAtStart = activeRef.current;
    const previous = activeRef.current?.speakerId === speaker
      ? activeRef.current : draftsRef.current.find(item => item.speakerId === speaker);
    try {
      const previousId = previous?.draftId;
      const replacing = previous && confirmedReplacement.current === previousId && !sameDraftAttempt(previous, setup);
      if (replacing && replacementWouldReleasePendingTake(previous)) {
        throw new DraftStoreError("conflict", "Assessment is pending; keep the saved take until its result is known");
      }
      if (previous?.take && !sameDraftAttempt(previous, setup) && !replacing) {
        throw new Error("Confirm replacement of the saved take before starting another attempt");
      }
      const saved = replacing ? await adapter.replaceSetup(setup, previous) : await adapter.saveSetup(setup, previous);
      if (replacing) confirmedReplacement.current = null;
      replaceListing(saved);
      if (activeRef.current !== activeAtStart) throw new DraftStoreError("conflict", "The active draft changed while saving.");
      if (replacing && previousId) forgetRetryMarkers(previousId);
      setCurrent(saved); setError(null);
      return saved;
    } catch (saveError) { confirmedReplacement.current = null; setError(saveError as DraftStoreError);
      if ((saveError as DraftStoreError).kind === "device_only_unavailable") setDeviceOnlyUnavailable(true);
      throw saveError; }
  });
  const replaceSetup: RecoveryContext["replaceSetup"] = (setup, previous) => enqueue(async () => {
    if (deviceOnlyUnavailable) throw new DraftStoreError("device_only_unavailable", "Local drafts are unavailable");
    try {
      if (replacementWouldReleasePendingTake(previous)) {
        throw new DraftStoreError("conflict", "Assessment is pending; keep the saved take until its result is known");
      }
      const saved = await adapter.replaceSetup(setup, previous);
      forgetRetryMarkers(previous.draftId);
      confirmedReplacement.current = null;
      setCurrent(saved); replaceListing(saved); setRecoveredFile(null); setError(null);
      return saved;
    } catch (replaceError) { confirmedReplacement.current = null; setError(replaceError as DraftStoreError);
      if ((replaceError as DraftStoreError).kind === "device_only_unavailable") setDeviceOnlyUnavailable(true);
      throw replaceError; }
  });
  const saveTake: RecoveryContext["saveTake"] = (setup, file, duration, method, progress) => enqueue(async () => {
    if (deviceOnlyUnavailable) throw new DraftStoreError("device_only_unavailable", "Local drafts are unavailable");
    let current = activeRef.current;
    if (!sameDraftAttempt(current, setup)) {
      throw new Error("Session setup has not been saved for this attempt");
    }
    try {
      const saved = await adapter.saveTake(current, file, duration, method, progress);
      replaceListing(saved);
      if (activeRef.current?.draftId !== current.draftId || activeRef.current.revision !== current.revision ||
          !sameDraftAttempt(activeRef.current, setup)) throw new DraftStoreError("conflict", "The active draft changed while saving.");
      setCurrent(saved); setError(null);
      return saved;
    } catch (saveError) { setError(saveError as DraftStoreError);
      if ((saveError as DraftStoreError).kind === "device_only_unavailable") setDeviceOnlyUnavailable(true);
      throw saveError; }
  });
  const markSubmission: RecoveryContext["markSubmission"] = (target, status, submission) => enqueue(async () => {
    if (deviceOnlyUnavailable) throw new DraftStoreError("device_only_unavailable", "Local drafts are unavailable");
    const current = activeRef.current;
    if (!adapter.supported || !current || current.draftId !== target.draftId ||
        current.revision !== target.revision || !sameDraftAttempt(current, target.setup)) {
      throw new DraftStoreError("conflict", "The submitting draft changed; resume it before retrying.");
    }
    let saved: SavedDraft;
    try { saved = await adapter.markSubmission(target, status, submission); }
    catch (submissionError) { setError(submissionError as DraftStoreError);
      if ((submissionError as DraftStoreError).kind === "device_only_unavailable") setDeviceOnlyUnavailable(true);
      throw submissionError; }
    if (!saved || saved.draftId !== target.draftId || saved.revision <= target.revision || saved.status !== status ||
        saved.submission?.uploadRequestId !== submission.uploadRequestId ||
        saved.submission?.assessmentRequestId !== submission.assessmentRequestId ||
        !sameDraftAttempt(saved, target.setup)) {
      throw new DraftStoreError("conflict", "The submission receipt was not saved to its draft.");
    }
    replaceListing(saved);
    if (!activeRef.current || activeRef.current.draftId !== target.draftId ||
        !sameDraftAttempt(activeRef.current, target.setup)) {
      throw new DraftStoreError("conflict", "The submitting draft changed; resume it before retrying.");
    }
    setCurrent(saved);
    setError(null);
    return saved;
  });
  useEffect(() => {
    if (!booted || !adapter.supported) return;
    const enteringHistoryOrReview = location.pathname.startsWith("/history") || location.pathname.startsWith("/review");
    if (bootReconciled.current && !enteringHistoryOrReview) return;
    bootReconciled.current = true;
    let cancelled = false;
    void enqueue(async () => {
      for (const entry of [...draftsRef.current]) {
        if (cancelled || !entry.submission) continue;
        const receipt = entry.submission;
        try {
          if (receipt.assessmentRequestId) {
            const found = await apiClient.getAssessmentByRequest(receipt.assessmentRequestId, {
              audioId: receipt.audioId, speakerId: entry.setup.speakerId, sharingFingerprint: receipt.requestFingerprint,
            });
            if (cancelled) return;
            if (receipt.assessmentId && receipt.assessmentId !== found.assessment_id) {
              throw new Error("Assessment receipt identity does not match the saved take");
            }
            if (found.status === "completed") {
              await verifyCompletedReport(entry, found);
              const latest = draftsRef.current.find(item => item.draftId === entry.draftId);
              if (latest?.revision !== entry.revision || latest.submission?.assessmentRequestId !== receipt.assessmentRequestId) continue;
            }
            recordReceiptStatus(entry.draftId, found.status);
            if (found.status === "completed") {
              await adapter.discard(entry.draftId);
              forgetRetryMarkers(entry.draftId);
              setHistoryPendingId(current => current === entry.draftId ? null : current);
              draftsRef.current = draftsRef.current.filter(item => item.draftId !== entry.draftId);
              setDrafts(draftsRef.current);
              if (activeRef.current?.draftId === entry.draftId && sameDraftAttempt(activeRef.current, entry.setup)) { setCurrent(null); setRecoveredFile(null); }
              const brief = readRetryDraft();
              if (brief && sameDraftAttempt(entry, brief)) clearRetryDraft();
            } else if (entry.status === "assessment_uncertain" ||
                (["failed", "cancelled"].includes(found.status) && receipt.lastConfirmedPhase !== found.status)) {
              const saved = await adapter.markSubmission(entry, "assessing", {
                ...receipt, assessmentId: found.assessment_id,
                lastConfirmedPhase: found.status === "failed" || found.status === "cancelled" ? found.status : "assessment",
              });
              replaceListing(saved);
              if (activeRef.current?.draftId === entry.draftId && sameDraftAttempt(activeRef.current, entry.setup)) setCurrent(saved);
            }
          } else if (receipt.uploadRequestId && !receipt.audioId) {
            if (!entry.take) continue;
            const found = await apiClient.getUploadByRequest(receipt.uploadRequestId, {
              sha256: entry.take.sha256, originalName: entry.take.originalFilename,
            });
            if (cancelled) return;
            const saved = await adapter.markSubmission(entry, "uploaded", {
              ...receipt, audioId: found.audio_id, lastConfirmedPhase: "upload",
            });
            replaceListing(saved);
            if (activeRef.current?.draftId === entry.draftId && sameDraftAttempt(activeRef.current, entry.setup)) setCurrent(saved);
          }
        } catch (lookupError) {
          if (!(lookupError instanceof ApiClientError && lookupError.responseStatus === 404)) {
            console.warn("Draft receipt reconciliation failed; the saved take remains available.", lookupError);
          }
        }
      }
    });
    return () => { cancelled = true; };
  }, [booted, adapter, location.pathname]);
  const discardActive = (retiredId?: string) => enqueue(async () => {
    const current = activeRef.current;
    if (!current || (retiredId && current.draftId !== retiredId)) return;
    const id = current.draftId;
    if (retiredId && !current.take) await cleanupSetup(current.speakerId, id);
    else await adapter.discard(id);
    forgetRetryMarkers(id);
    setHistoryPendingId(null);
    if (activeRef.current?.draftId === id) {
      setCurrent(null); setRecoveredFile(null);
    }
    draftsRef.current = draftsRef.current.filter(item => item.draftId !== id);
    setDrafts(draftsRef.current);
    setError(null);
  });
  useEffect(() => {
    if (!adapter.supported || assessmentState !== "completed" || !completedReportId ||
        !sameDraftAttempt(active, currentSetup) || !active.submission?.assessmentRequestId ||
        !active.submission.assessmentId || active.submission.assessmentId !== appStore.getState().recording.job.assessmentId ||
        completionCleanupId.current === active.draftId) return;
    // A matching foreground report releases the take. Deletion still requires independent verification.
    setForegroundRequest(active.submission.assessmentRequestId);
    const completed = active;
    completionCleanupId.current = completed.draftId;
    void enqueue(async () => {
      if (activeRef.current?.draftId !== completed.draftId || activeRef.current.revision !== completed.revision) {
        completionCleanupId.current = null;
        return;
      }
      try {
        const receipt = completed.submission!;
        const found = await apiClient.getAssessmentByRequest(receipt.assessmentRequestId, {
          audioId: receipt.audioId, speakerId: completed.setup.speakerId, sharingFingerprint: receipt.requestFingerprint,
        });
        await verifyCompletedReport(completed, found, completedReportId);
        if (activeRef.current?.draftId !== completed.draftId || activeRef.current.revision !== completed.revision ||
            draftsRef.current.find(entry => entry.draftId === completed.draftId)?.revision !== completed.revision) {
          completionCleanupId.current = null;
          return;
        }
        // A failed discard leaves the verified local copy available for cleanup retry.
        recordReceiptStatus(completed.draftId, "completed");
        await adapter.discard(completed.draftId);
        forgetRetryMarkers(completed.draftId);
        setHistoryPendingId(null);
        draftsRef.current = draftsRef.current.filter(item => item.draftId !== completed.draftId);
        setDrafts(draftsRef.current);
        setCurrent(null); setRecoveredFile(null);
        const brief = readRetryDraft();
        if (brief && sameDraftAttempt(completed, brief)) clearRetryDraft();
        setError(null);
      } catch (cleanupError) {
        completionCleanupId.current = null;
        setError(cleanupError as DraftStoreError);
      }
    });
  }, [adapter, active, assessmentState, completedReportId, currentSetup, completionCleanupRetry]);
  const discard = async (id: string): Promise<boolean> => {
    setBusy(true);
    return enqueue(async () => { try {
      await adapter.discard(id);
      forgetRetryMarkers(id);
      if (activeRef.current?.draftId === id) setHistoryPendingId(null);
      draftsRef.current = draftsRef.current.filter(item => item.draftId !== id);
      setDrafts(draftsRef.current);
      const remainingUnreadable = unreadableIds.filter(item => item !== id);
      setUnreadableIds(remainingUnreadable);
      if (activeRef.current?.draftId === id) { setCurrent(null); setRecoveredFile(null); clearRecording(); }
      setConfirmDiscard(null); setError(null);
      if (!draftsRef.current.length && !remainingUnreadable.length && !legacy) { setChoosing(false); setManaging(false); }
      return true;
    } catch (discardError) { setError(discardError as DraftStoreError); return false; }
    finally { setBusy(false); } });
  };
  const prepareNewAttempt = async (speakerId: string): Promise<boolean> => {
    const existing = draftsRef.current.find(item => item.speakerId === normalizedLearner(speakerId));
    if (existing && !await confirmLocalDraft(translate("draft.replace_setup_detail", {
      learner: existing.setup.speakerId,
      task: existing.setup.themeLabel || existing.setup.promptText,
      size: existing.take ? `${(existing.take.size / 1024 / 1024).toFixed(1)} MiB` : "0 MiB",
    }))) return false;
    confirmedReplacement.current = existing?.draftId ?? null;
    if (!existing) setCurrent(null);
    setRecoveredFile(null);
    return true;
  };
  const resolveRetryParent = async (entry: SavedDraft): Promise<SavedDraft> => {
    const parent = entry.setup.retryOfSessionId;
    if (!parent) return entry;
    // A submission receipt freezes the request, including its retry parent.
    // History reconciliation may observe that request, but cannot rewrite it.
    if (entry.submission || (entry.status !== "setup" && entry.status !== "take_ready")) {
      forgetRetryMarkers(entry.draftId);
      return entry;
    }
    let detached = false;
    try {
      const detail = await apiClient.getHistoryDetail(parent);
      const provenance = detail.payload.restored_from;
      const restoredAt = provenance && typeof provenance === "object" && !Array.isArray(provenance)
        ? (provenance as Record<string, unknown>).restored_at_ms : undefined;
      detached = typeof restoredAt === "number" && Number.isFinite(restoredAt) && entry.createdAt <= restoredAt ||
        Boolean(provenance && restoredAt === undefined && hasRestoredRetryParent(entry.draftId, parent));
    } catch (error) {
      if (error instanceof ApiClientError && error.responseStatus === 404) detached = true;
      else throw new DraftStoreError("history", "Could not verify the retry parent in journal history");
    }
    if (detached) {
      const saved = await adapter.detachRetry(entry);
      forgetRetryMarkers(entry.draftId);
      return saved;
    }
    forgetRetryMarkers(entry.draftId);
    return entry;
  };
  const resume = (entry: SavedDraft) => {
    setBusy(true);
    void enqueue(async () => { try {
      const latest = draftsRef.current.find(item => item.draftId === entry.draftId);
      if (!latest) return;
      if (latest.expiresAt <= Date.now()) {
        await adapter.discard(latest.draftId);
        forgetRetryMarkers(latest.draftId);
        draftsRef.current = draftsRef.current.filter(item => item.draftId !== entry.draftId);
        setDrafts(draftsRef.current);
        if (!draftsRef.current.length && !unreadableIds.length && !legacy) { setChoosing(false); setManaging(false); }
        return;
      }
      let saved = latest;
      let historyPending = false;
      try { saved = await resolveRetryParent(latest); }
      catch (lookupError) {
        if (lookupError instanceof DraftStoreError && lookupError.kind === "history") historyPending = true;
        else throw lookupError;
      }
      if (saved !== latest) replaceListing(saved);
      const file = saved.take ? await adapter.loadTake(saved) : null;
      applySetup(saved.setup);
      const status = receiptStatusesRef.current[saved.draftId];
      if (status && saved.submission?.assessmentId) {
        const lastPhase = status === "cancelled" ? await cancelledLastPhase(saved.submission.assessmentId) : undefined;
        appStore.getState().setRecordingJob({ assessmentId: saved.submission.assessmentId, status,
          phase: lastPhase || status, progress: ["completed", "failed", "cancelled"].includes(status) ? 1 : 0,
          tutorMayBill: status === "cancelled" && !lastPhase ? undefined
            : tutorMayBillFromReceipt(saved.submission.frozenRequestBody) });
      }
      setCurrent(saved);
      setRecoveredFile(file);
      setChoosing(false);
      setManaging(false);
      setError(null);
      setHistoryPendingId(historyPending ? saved.draftId : null);
      navigate(saved.take || (saved.setup.retryOfSessionId && saved.setup.retryGoalEligible) ? "/speak" : "/session-setup", { replace: true });
    } catch (resumeError) {
      setError(resumeError as DraftStoreError);
      if (["unreadable", "lost_key"].includes((resumeError as DraftStoreError).kind)) {
        setUnreadableIds(previous => [...new Set([...previous, entry.draftId])]);
        draftsRef.current = draftsRef.current.filter(item => item.draftId !== entry.draftId);
        setDrafts(draftsRef.current);
      }
    } finally { setBusy(false); } });
  };
  const context: RecoveryContext = {
    supported: adapter.supported && !deviceOnlyUnavailable, browserOnly: !adapter.supported, active, drafts, hasStoredEntries: Boolean(drafts.length || unreadableIds.length), recoveredFile, error,
    hasUnsentTake: Boolean(active?.take || recoveredFile) && (!active || receiptStatuses[active.draftId] !== "completed") &&
      (!foregroundRequest || active?.submission?.assessmentRequestId !== foregroundRequest),
    retryParentCheckPending: Boolean(active && historyPendingId === active.draftId),
    saveSetup, replaceSetup, saveTake, markSubmission, prepareNewAttempt, discardActive, discardDraft: discard,
    leaveActive: () => { setCurrent(null); setRecoveredFile(null); setError(null); setHistoryPendingId(null); },
    clearError: () => setError(null),
    clearRecoveredFile: () => setRecoveredFile(null),
    reloadActiveTake: () => enqueue(async () => {
      if (!activeRef.current?.take) return;
      try { setRecoveredFile(await adapter.loadTake(activeRef.current)); setError(null); }
      catch (loadError) { setError(loadError as DraftStoreError); }
    }),
    findLearner: speakerId => draftsRef.current.find(item => item.speakerId === normalizedLearner(speakerId)),
    manageDrafts: () => { setManaging(true); setChoosing(true); },
    reconcileActiveRetryParent: () => enqueue(async () => {
      const entry = activeRef.current;
      if (!entry?.setup.retryOfSessionId) return;
      let saved: SavedDraft;
      try { saved = await resolveRetryParent(entry); }
      catch (lookupError) {
        if (lookupError instanceof DraftStoreError && lookupError.kind === "history") setHistoryPendingId(entry.draftId);
        throw lookupError;
      }
      setHistoryPendingId(null);
      if (saved !== entry) {
        setCurrent(saved); replaceListing(saved);
        if (sameDraftAttempt(entry, appStore.getState().draft)) {
          appStore.getState().updateDraft({ retryOfSessionId: "", retryGoalEligible: false });
        }
      }
    }),
  };
  const pending = choosing && (drafts.length > 0 || unreadableIds.length > 0 || (!deviceOnlyUnavailable && (legacy || error || managing)));
  const recoveryCard = (
      <Card as="section" data-testid="draft.recovery" style={{ display: "grid", gap: "var(--space-3)" }}>
        <h1 ref={heading} tabIndex={-1}>{translate("draft.resume_title")}</h1>
        <p>{translate(readDesktopRuntimeBridge().draftStorageMode === "device-only" ? "draft.privacy_device_only" : "draft.privacy")}</p>
        {legacy && readDesktopRuntimeBridge().draftStorageMode === "device-only" ? <p>{translate("draft.privacy_legacy_brief")}</p> : null}
        {drafts.map(entry => <div key={entry.draftId} data-testid="draft.entry">
          <h2>{entry.setup.speakerId} · {entry.setup.themeLabel || entry.setup.promptText}</h2>
          <p>{translate(entry.take ? "draft.recorded_at" : "draft.edited_at", { date: new Date(entry.take?.captureEndedAt ?? entry.updatedAt).toLocaleString(locale) })}</p>
          <p>{translate(entry.take ? "draft.take_saved" : "draft.setup_saved", { date: new Date(entry.expiresAt).toLocaleString(locale) })}</p>
          {entry.expiresAt - Date.now() < 24 * 60 * 60 * 1000 && <p>{translate("draft.expires_soon")}</p>}
          {entry.take && <p>{!entry.submission ? translate("draft.not_sent") : receiptStatuses[entry.draftId] === "failed"
            ? translate("draft.assessment_failed") : receiptStatuses[entry.draftId] === "cancelled"
            ? translate("draft.assessment_cancelled") : receiptStatuses[entry.draftId] === "queued" || receiptStatuses[entry.draftId] === "running"
            ? translate("draft.assessment_pending") : entry.status === "uploaded"
            ? translate("draft.upload_confirmed") : translate("draft.submission_uncertain")}</p>}
          {entry.setup.retryOfSessionId && hasRestoredRetryParent(entry.draftId, entry.setup.retryOfSessionId) && <p>{translate("draft.restored_parent_conflict")}</p>}
          {entry.setup.retryOfSessionId && hasFreshRetryParent(entry.draftId, entry.setup.retryOfSessionId) && <p>{translate("draft.fresh_parent_check")}</p>}
          {confirmDiscard === entry.draftId ? <div role="group" aria-label={translate("draft.discard_confirm_title")}>
            <p>{translate("draft.discard_confirm", { learner: entry.setup.speakerId, task: entry.setup.themeLabel, size: entry.take ? `${(entry.take.size / 1024 / 1024).toFixed(1)} MiB` : "0 MiB" })}</p>
            <Button disabled={busy} onClick={() => void discard(entry.draftId)}>{translate("draft.discard_action")}</Button>
            <Button onClick={() => setConfirmDiscard(null)}>{translate("draft.cancel")}</Button>
          </div> : <div style={{ display: "flex", gap: "var(--space-2)" }}>
            <Button variant="primary" disabled={busy} onClick={() => void resume(entry)}>{translate("draft.resume_action")}</Button>
            <Button disabled={busy} onClick={() => setConfirmDiscard(entry.draftId)}>{translate("draft.discard_action")}</Button>
          </div>}
        </div>)}
        {unreadableIds.map(id => <div key={id} data-testid="draft.unreadable">
          <p>{translate("draft.unreadable")}</p>
          {confirmDiscard === id ? <div><p>{translate("draft.unreadable_discard_confirm")}</p>
            <Button disabled={busy} onClick={() => void discard(id)}>{translate("draft.discard_action")}</Button>
            <Button onClick={() => setConfirmDiscard(null)}>{translate("draft.cancel")}</Button></div>
            : <Button onClick={() => setConfirmDiscard(id)}>{translate("draft.discard_action")}</Button>}
        </div>)}
        {legacy && <div data-testid="draft.legacy">
          <p>{translate("draft.legacy_conflict", { learner: legacy.draft.speakerId, date: new Date(legacy.createdAt + 7 * 24 * 60 * 60 * 1000).toLocaleString(locale) })}</p>
          <Button onClick={() => { clearRetryDraft(); setLegacy(null); if (!drafts.length && !unreadableIds.length && !error) { setChoosing(false); setManaging(false); } }}>{translate("draft.discard_legacy")}</Button>
        </div>}
        {error && !deviceOnlyUnavailable && <p role="alert">{translate(draftStoreErrorKey(error.kind))}</p>}
        {error && !["limit", "format", "format_caf", "device_only_unavailable"].includes(error.kind) && <Button disabled={busy} onClick={retryBoot}>{translate("draft.retry_listing")}</Button>}
        <Button variant="quiet" onClick={() => { setChoosing(false); setManaging(false); }}>{translate("draft.continue_without_resume")}</Button>
      </Card>
  );
  return <Context.Provider value={context}>
    {deviceOnlyUnavailable && <StatusBanner title={translate("draft.device_only_unavailable")} tone="warning" urgent />}
    {!booted ? <p role="status">{translate("journey.loading")}</p> : pending && !managing ? recoveryCard : <>
      {managing && recoveryCard}
      {active && historyPendingId === active.draftId && <StatusBanner title={translate("draft.history_error")} tone="warning">
        <Button onClick={() => void context.reconcileActiveRetryParent().catch(() => undefined)}>{translate("draft.retry_history_check")}</Button>
      </StatusBanner>}
      {children}</>}
  </Context.Provider>;
};
