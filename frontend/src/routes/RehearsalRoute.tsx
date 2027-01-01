import { useTakeGuard } from "@/lib/setup/useTakeGuard";
import { CloudConsentDetails, rememberedCloudConsent, rememberCloudConsent, requiresCloudConsent, requiresFreshTutorConsent, useSharingRoute, SharingSummary } from "@/lib/setup/sharing";
import { LOCAL_WHISPER_MODEL } from "@/lib/setup/useWhisperModelDownload";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { RecorderPanel } from "@/components/speak/RecorderPanel";
import { RehearsalAudio } from "@/components/speak/RehearsalAudio";
import { CompactFixList } from "@/components/review/CompactFixList";
import { WarningsPanel, failedPaidTutorRequest } from "@/components/review/WarningsPanel";
import { reviewEligibilityState, selectReviewSummary, visibleCoachingText } from "@/components/review/ReviewSummary";
import { apiClient, ApiClientError } from "@/lib/api/client";
import type { AssessmentStatusResponse, JsonRecord, SharingRoute } from "@/lib/api/types";
import { createTranslator } from "@/lib/i18n";
import { hasModelGeneratedFeedback } from "@/lib/feedbackProvenance";
import { formatRecoveryAllowed } from "@/lib/setup/formatRecovery";
import { findAcceptedHistoryResume, findAcceptedResume, runningResumeJob } from "@/lib/setup/resumeRecovery";
import { AssessmentAgeError, assessmentFeedbackRestriction } from "@/lib/setup/assessmentAgePolicy";
import { readAgeBand } from "@/lib/setup/ageGate";
import { isReviewableTake } from "@/lib/recordingPolicy";
import { formatDisplayedScore } from "@/lib/displayScore";
import { useAppStore, useAssessmentMode } from "@/lib/state/appStore";
import type { CefrLevel } from "@/lib/state/sessionDraft";
import { clockText, createRehearsal, retryPart, secondsRemaining, type Rehearsal, type RehearsalLanguage } from "@/lib/rehearsal/session";
import { type JournalAccess, withJournalLock, deleteRehearsal, getRehearsal, listRehearsals, loadPartRecording, savePartRecording, saveRehearsal } from "@/lib/rehearsal/storage";
import styles from "./RehearsalRoute.module.css";

const record = (value: unknown): JsonRecord => value && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : {};
const waitForPoll = (signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  const abort = () => { clearTimeout(timer); reject(new DOMException("Aborted", "AbortError")); };
  const timer = window.setTimeout(() => { signal.removeEventListener("abort", abort); resolve(); }, 1000);
  signal.addEventListener("abort", abort, { once: true });
  if (signal.aborted) abort();
});

export const RehearsalRoute = () => {
  const navigate = useNavigate();
  const setMicrophoneStatus = useAppStore(state => state.setMicrophoneStatus);
  const microphoneSetupPassed = useAppStore(state => state.microphoneSetupPassed);
  const microphoneDeviceId = useAppStore(state => state.microphoneDeviceId);
  const microphoneVoiceProcessing = useAppStore(state => state.microphoneVoiceProcessing);
  const locale = useAppStore(state => state.preferences.uiLocale);
  const feedbackMode = useAppStore(state => state.preferences.feedbackMode);
  const getFeedbackMode = useAssessmentMode(feedbackMode === "chatgpt_handoff");
  const draft = useAppStore(state => state.draft);
  const translate = createTranslator(locale);
  const t = (key: string, vars?: Record<string, string | number>) => translate(`rehearsal.${key}`, vars);
  const [language, setLanguage] = useState<RehearsalLanguage>(draft.learningLanguage === "it" ? "it" : "en");
  const [goal, setGoal] = useState<CefrLevel>(draft.cefrLevel);
  const speaker = draft.speakerId;
  const updateDraft = useAppStore(state => state.updateDraft);
  const [saved, setSaved] = useState<Rehearsal[]>([]);
  const [session, setSession] = useState<Rehearsal | null>(null);
  const [, setRemaining] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [fileDurationSec, setFileDurationSec] = useState<number | null>(null);
  const [preview, setPreview] = useState("");
  const [recordingActive, setRecordingActive] = useState(false);
  const [busy, setBusy] = useState(false);
  useTakeGuard(recordingActive || busy, Boolean(file));
  const [openingReports, setOpeningReports] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [cloudConsentPending, setCloudConsentPending] = useState(false);
  const [resumeConsent, setResumeConsent] = useState<{ index: number; reportId: string; route: SharingRoute } | null>(null);
  const [resumeConflict, setResumeConflict] = useState<{ sessionId: string; partId: string; index: number; jobId: string; requestId: string; routeLabel: string } | null>(null);
  const resumeInFlight = useRef(false);
  const cloudConsentTarget = useRef<{ sessionId: string; partId: string; fingerprint: string } | null>(null);
  const [reports, setReports] = useState<Record<string, JsonRecord>>({});
  const [reportLoadStates, setReportLoadStates] = useState<Record<string, "loading" | "failed">>({});
  const [deleteId, setDeleteId] = useState("");
  const mounted = useRef(true);
  const controller = useRef<AbortController | null>(null);
  const operationRunning = useRef(false);
  const runtime = useQuery({ queryKey: ["runtime"], queryFn: () => apiClient.getRuntime() });
  const settings = useQuery({ queryKey: ["runtime", "settings"], queryFn: () => apiClient.getRuntimeSettings() });

  const practiceOnly = feedbackMode === "chatgpt_handoff";
  const sharingQuery = useSharingRoute(practiceOnly ? {
    provider: "chatgpt_handoff", llm_model: "", whisper: LOCAL_WHISPER_MODEL,
  } : undefined);

  useEffect(() => {
    mounted.current = true;
    listRehearsals().then(items => { if (mounted.current) setSaved(items); }).catch(() => {
      if (mounted.current) setError(translate("rehearsal.storage_error"));
    });
    return () => { mounted.current = false; controller.current?.abort(); };
  }, []);
  useEffect(() => {
    if (!file) { setPreview(""); return; }
    const url = URL.createObjectURL(file); setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  useEffect(() => {
    if (session?.phase !== "preparation" || !session.preparationEndsAt) return;
    const deadline = session.preparationEndsAt;
    const update = () => setRemaining(secondsRemaining(deadline));
    update(); const timer = window.setInterval(update, 250);
    return () => clearInterval(timer);
  }, [session?.phase, session?.preparationEndsAt]);

  const persist = async (next: Rehearsal, maintenanceHeld?: JournalAccess) => {
    const stored = await saveRehearsal(next, maintenanceHeld);
    next.revision = stored.revision;
    if (mounted.current) {
      setSession(structuredClone(next));
      setSaved(items => [structuredClone(next), ...items.filter(item => item.id !== next.id)].sort((a, b) => b.createdAt.localeCompare(a.createdAt)));
    }
  };
  const operate = async (operation: () => Promise<void>) => {
    if (operationRunning.current) return;
    operationRunning.current = true;
    setBusy(true); setError("");
    try { await operation(); }
    catch (cause) { if (mounted.current && !(cause instanceof DOMException && cause.name === "AbortError")) setError(cause instanceof DOMException && cause.name === "QuotaExceededError" ? t("storage_error") : cause instanceof AssessmentAgeError ? translate(cause.messageKey) : cause instanceof Error ? cause.message : t("storage_error")); }
    finally { operationRunning.current = false; if (mounted.current) { setBusy(false); setStatus(""); } }
  };
  const open = async (savedSession: Rehearsal) => {
    setOpeningReports(true);
    try {
      const next = await getRehearsal(savedSession.id);
      if (!next) throw new Error(t("recording_missing"));
      setResumeConflict(null);
      setSaved(items => [next, ...items.filter(item => item.id !== next.id)]);
      const reportIds = next.parts.flatMap(part => part.reportId ? [part.reportId] : []);
      setFile(null); setReports({}); setReportLoadStates(Object.fromEntries(reportIds.map(id => [id, "loading" as const])));
      setSession(next); setError(""); setDeleteId("");
      await Promise.allSettled(reportIds.map(async reportId => {
        try {
          const detail = await apiClient.getHistoryDetail(reportId);
          if (!detail.payload?.report) throw new Error(t("report_missing"));
          if (!mounted.current) return;
          setReports(items => ({ ...items, [reportId]: detail.payload }));
          setReportLoadStates(items => {
            const updated = { ...items };
            delete updated[reportId];
            return updated;
          });
        } catch {
          if (mounted.current) setReportLoadStates(items => ({ ...items, [reportId]: "failed" }));
        }
      }));
    } finally {
      if (mounted.current) setOpeningReports(false);
    }
  };
  const start = () => operate(async () => {
    if ((!runtime.data?.configured && !practiceOnly) || !speaker.trim()) return;
    const next = createRehearsal(language, goal, speaker, { provider: practiceOnly ? "chatgpt_handoff" : runtime.data?.provider || "",
      model: practiceOnly ? "" : runtime.data?.model || "", baseUrl: practiceOnly ? "" : runtime.data?.base_url || "",
      whisper: LOCAL_WHISPER_MODEL, feedbackLanguage: locale });
    setResumeConflict(null);
    await persist(next); setReports({}); setReportLoadStates({}); setFile(null);
  });
  const remaining = session?.preparationEndsAt ? secondsRemaining(session.preparationEndsAt) : 0;
  const index = session?.parts.findIndex(part => !part.recorded) ?? -1;
  const currentPart = session && index >= 0 ? session.parts[index] : undefined;
  const saveRecording = () => operate(async () => {
    if (!session || !file || !isReviewableTake(fileDurationSec ?? 0) || index < 0) return;
    const next = { ...session, parts: session.parts.map((part, i) => i === index ? { ...part, recorded: true } : part) };
    if (next.parts.every(part => part.recorded)) next.phase = "review";
    const stored = await savePartRecording(next, index, file);
    next.revision = stored.revision;
    setFile(null); setFileDurationSec(null); setSession(next); setSaved(items => [next, ...items.filter(item => item.id !== next.id)]);
  });
  const analyse = (consentConfirmed = false) => {
    if (!session) return;
    setCloudConsentPending(false);
    void operate(async () => {
    const abort = new AbortController(); controller.current = abort;
    if (!navigator.locks) throw new Error(t("locking_unavailable"));
    await withJournalLock(access => navigator.locks.request(`rehearsal:${session.id}`, { ifAvailable: true }, async lock => {
    if (!lock) throw new Error(t("locked"));
    let current = await getRehearsal(session.id);
    if (!current) throw new Error(t("recording_missing"));
    const route = sharingQuery.data;
    for (const part of current.parts) {
      if (!part.assessmentRequestId || !part.assessmentRequestFingerprint || !part.audioId || part.jobId || part.reportId) continue;
      try {
        const found = await apiClient.getAssessmentByRequest(part.assessmentRequestId, {
          audioId: part.audioId, speakerId: current.speaker,
          sharingFingerprint: part.assessmentRequestFingerprint,
        });
        part.jobId = found.assessment_id;
      } catch (cause) {
        if (!(cause instanceof ApiClientError && cause.responseStatus === 404)) throw cause;
      }
      part.assessmentRequestId = undefined;
      part.assessmentRequestFingerprint = undefined;
      await persist(current, access);
    }
    const cloudFeedback = requiresCloudConsent(route);
    const rememberedConsent = route?.available ? rememberedCloudConsent(route) : false;
    const billedTutor = requiresFreshTutorConsent(route);
    let startedPaidJob = false;
    let consentChecked = false;
    for (let i = 0; i < current.parts.length; i++) {
      abort.signal.throwIfAborted();
      const part = current.parts[i];
      if (part.reportId) continue;
      setStatus(t("analysing", { part: i + 1, total: current.parts.length }));
      if (!part.jobId) {
        if (!route?.available) throw new Error(translate("sharing.unavailable"));
        if (consentConfirmed && !consentChecked) {
          const target = cloudConsentTarget.current;
          if (!target || target.fingerprint !== route.fingerprint) throw new Error(translate("sharing.changed"));
          if (target.sessionId !== current.id || target.partId !== part.id) {
            cloudConsentTarget.current = { sessionId: current.id, partId: part.id, fingerprint: route.fingerprint };
            if (mounted.current) setSession(structuredClone(current));
            setCloudConsentPending(true);
            return;
          }
          consentChecked = true;
        }
        const ageRestriction = assessmentFeedbackRestriction(readAgeBand(), route, getFeedbackMode());
        if (ageRestriction) throw new AssessmentAgeError(ageRestriction);
        if (cloudFeedback && !consentConfirmed && !rememberedConsent) {
          cloudConsentTarget.current = { sessionId: current.id, partId: part.id, fingerprint: route.fingerprint };
          setCloudConsentPending(true);
          return;
        }
        cloudConsentTarget.current = null;
        const refreshed = await sharingQuery.refetch();
        const refreshedAgeRestriction = assessmentFeedbackRestriction(readAgeBand(), refreshed.data, getFeedbackMode());
        if (refreshedAgeRestriction) throw new AssessmentAgeError(refreshedAgeRestriction);
        if (!refreshed.data?.available || !sharingQuery.data?.available || refreshed.data.fingerprint !== sharingQuery.data.fingerprint) throw new Error(translate("sharing.changed"));
        current.runtime = { ...current.runtime, provider: refreshed.data.analysis.provider, model: refreshed.data.analysis.model, baseUrl: "", whisper: refreshed.data.audio.local ? refreshed.data.audio.model : current.runtime.whisper };
        if (!part.audioId) {
          const blob = await loadPartRecording(current, i);
          if (!blob) throw new Error(t("recording_missing"));
          const limits = await apiClient.getUploadLimits({ signal: abort.signal });
          if (blob.size > limits.available_bytes) throw new Error(translate("speak.upload_disk_error"));
          const upload = await apiClient.uploadAudio(new File([blob], `rehearsal-${i + 1}.${blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm"}`, { type: blob.type }), { signal: abort.signal });
          part.audioId = upload.audio_id; await persist(current, access);
        }
        abort.signal.throwIfAborted();
        part.assessmentRequestId = crypto.randomUUID();
        part.assessmentRequestFingerprint = refreshed.data.fingerprint;
        await persist(current, access);
        abort.signal.throwIfAborted();
        let job;
        try { job = await apiClient.createAssessment({ request_id: part.assessmentRequestId, sharing_fingerprint: refreshed.data.fingerprint, cloud_feedback_consent: cloudFeedback && (consentConfirmed || rememberedConsent), audio_id: part.audioId, input_method: "record", whisper: refreshed.data.audio.local ? refreshed.data.audio.model : current.runtime.whisper,
          ...(part.resumeAssessmentId ? { resume_assessment_id: part.resumeAssessmentId } : {}),
          provider: refreshed.data.analysis.provider, llm_model: refreshed.data.analysis.model,
          expected_language: current.language, feedback_language: current.runtime.feedbackLanguage, speaker_id: current.speaker,
          task_family: part.taskFamily || "free_monologue", theme: part.prompt, target_duration_sec: part.durationSec, target_cefr: current.goal,
          prompt_id: part.id, prompt_text: part.prompt, retry_of_session_id: part.retryOf || "",
          label: `rehearsal-${current.id}-part-${i + 1}`, notes: "App-authored solo rehearsal; no partner interaction assessed." }, { getFeedbackMode }); }
        catch (cause) {
          if (cause instanceof ApiClientError && cause.code === "sharing_changed") {
            await sharingQuery.refetch();
            throw new Error(translate("sharing.changed"));
          }
          if (cause instanceof ApiClientError && [400, 404, 410, 422].includes(cause.responseStatus)) {
            part.resumeAssessmentId = undefined; part.audioId = undefined;
            part.assessmentRequestId = undefined; part.assessmentRequestFingerprint = undefined;
            await persist(current, access);
          }
          throw cause;
        }
        // Persist the accepted job even if navigation happened during creation.
        part.resumeAssessmentId = undefined; part.jobId = job.assessment_id;
        part.assessmentRequestId = undefined; part.assessmentRequestFingerprint = undefined;
        await persist(current, access);
        if (billedTutor) startedPaidJob = true;
      }
      let result: AssessmentStatusResponse;
      do {
        abort.signal.throwIfAborted();
        try { result = await apiClient.getAssessmentStatus(part.jobId, { signal: abort.signal }); }
        catch (cause) {
          if (cause instanceof ApiClientError && cause.responseStatus === 404) {
            part.jobId = undefined; part.audioId = undefined; await persist(current, access);
          }
          throw cause;
        }
        if (result.status === "queued" || result.status === "running") await waitForPoll(abort.signal);
      } while (result.status === "queued" || result.status === "running");
      if (result.status !== "completed" || !result.payload) {
        if (result.error?.code === "sharing_changed" || result.error?.code === "review_limit") {
          part.resumeAssessmentId = part.audioId ? part.jobId : undefined;
          part.jobId = undefined;
          await persist(current, access);
          await sharingQuery.refetch();
          throw new Error(result.error.code === "review_limit" ? result.error.code : translate("sharing.changed"));
        }
        part.jobId = undefined; part.audioId = undefined; await persist(current, access);
        throw new Error(result.error?.detail || t("analysis_failed"));
      }
      const report = record(result.payload.report);
      if (typeof report.session_id !== "string" || !report.session_id) {
        part.jobId = undefined; part.audioId = undefined; await persist(current, access);
        throw new Error(t("analysis_failed"));
      }
      part.reportId = report.session_id;
      if (mounted.current) setReportLoadStates(items => ({ ...items, [part.reportId!]: "loading" }));
      await persist(current, access);
      if (mounted.current) {
        setReports(items => ({ ...items, [part.reportId!]: result.payload! }));
        setReportLoadStates(items => {
          const updated = { ...items };
          delete updated[part.reportId!];
          return updated;
        });
      }
      current = structuredClone(current);
      if (startedPaidJob) return;
    }
    }));
    });
  };

  const resumeSavedPart = (index: number, consentConfirmed = false, runningJobId = "") => {
    if (!session || resumeInFlight.current) return;
    if (runningJobId && (resumeConflict?.sessionId !== session.id || resumeConflict.partId !== session.parts[index]?.id ||
        resumeConflict.index !== index || resumeConflict.jobId !== runningJobId)) return;
    resumeInFlight.current = true;
    void operate(async () => {
      const abort = new AbortController(); controller.current = abort;
      if (!navigator.locks) throw new Error(t("locking_unavailable"));
      await withJournalLock(access => navigator.locks.request(`rehearsal:${session.id}`, { ifAvailable: true }, async lock => {
        if (!lock) throw new Error(t("locked"));
        const current = await getRehearsal(session.id);
        const part = current?.parts[index];
        if (!current || !part?.reportId) throw new Error(t("recording_missing"));
        if (runningJobId && (resumeConflict?.sessionId !== current.id || resumeConflict.partId !== part.id ||
            resumeConflict.jobId !== runningJobId)) throw new Error(t("recording_missing"));
        const oldReportId = part.reportId;
        setStatus(t("analysing", { part: index + 1, total: current.parts.length }));
        let adoptJobId = runningJobId;
        if (adoptJobId && ((part.resumeJobId && part.resumeJobId !== adoptJobId) ||
            (part.resumeRequestId !== resumeConflict?.requestId && part.resumeJobId !== adoptJobId))) {
          setResumeConflict(null);
          adoptJobId = "";
        }
        if (adoptJobId) {
          part.resumeJobId = runningJobId;
          part.resumeRequestId = undefined;
          part.resumeRequestFingerprint = undefined;
          setResumeConflict(null);
          await persist(current, access);
        }
        if (!part.resumeJobId && part.resumeRequestId && part.resumeRequestFingerprint) {
          const found = part.audioId ? await findAcceptedResume(part.resumeRequestId, {
            audioId: part.audioId, speakerId: current.speaker,
            sharingFingerprint: part.resumeRequestFingerprint,
          }) : await findAcceptedHistoryResume(oldReportId, part.resumeRequestId, part.resumeRequestFingerprint);
          if (found) part.resumeJobId = found.assessment_id;
          part.resumeRequestId = undefined;
          part.resumeRequestFingerprint = undefined;
          await persist(current, access);
        }
        if (!part.resumeJobId) {
          const route = await apiClient.getResumeSharingRoute(oldReportId);
          if (!route.available) throw new Error(translate("sharing.unavailable"));
          const savedReport = record(record(reports[oldReportId]).report);
          const warnings = Array.isArray(savedReport.warnings) ? savedReport.warnings : [];
          if (warnings.includes("paid_tutor_format_unsupported") &&
              !formatRecoveryAllowed(savedReport, route)) {
            throw new Error(translate("review.warning_codes.paid_tutor_format_unsupported"));
          }
          const restriction = assessmentFeedbackRestriction(readAgeBand(), route, getFeedbackMode());
          if (restriction) throw new AssessmentAgeError(restriction);
          const cloudFeedback = requiresCloudConsent(route);
          const rememberedConsent = rememberedCloudConsent(route);
          if (cloudFeedback && !consentConfirmed && !rememberedConsent) {
            setResumeConsent({ index, reportId: oldReportId, route });
            return;
          }
          if (consentConfirmed && (resumeConsent?.reportId !== oldReportId || resumeConsent.route.fingerprint !== route.fingerprint)) {
            throw new Error(translate("sharing.changed"));
          }
          setResumeConsent(null);
          part.resumeRequestId = crypto.randomUUID();
          part.resumeRequestFingerprint = route.fingerprint;
          await persist(current, access);
          abort.signal.throwIfAborted();
          let job;
          try {
            job = await apiClient.resumeHistory(oldReportId, part.resumeRequestId, route.fingerprint,
              cloudFeedback && (consentConfirmed || rememberedConsent), getFeedbackMode);
          } catch (cause) {
            const running = runningResumeJob(cause);
            if (running) {
              setResumeConflict({ sessionId: current.id, partId: part.id, index,
                requestId: part.resumeRequestId || "", ...running });
              throw new Error(translate("review.resume_running"));
            }
            if (cause instanceof ApiClientError && cause.responseStatus >= 400 && cause.responseStatus < 500 &&
                cause.responseStatus !== 408 && (cause.responseStatus !== 409 ||
                  ["sharing_changed", "review_limit", "validation_error"].includes(cause.code))) {
              part.resumeRequestId = undefined;
              part.resumeRequestFingerprint = undefined;
              await persist(current, access);
            }
            throw cause;
          }
          part.resumeJobId = job.assessment_id;
          part.resumeRequestId = undefined;
          part.resumeRequestFingerprint = undefined;
          await persist(current, access);
        }
        setStatus(t("analysing", { part: index + 1, total: current.parts.length }));
        let result: AssessmentStatusResponse;
        try {
          do {
            abort.signal.throwIfAborted();
            result = await apiClient.getAssessmentStatus(part.resumeJobId!, { signal: abort.signal });
            if (result.status === "queued" || result.status === "running") await waitForPoll(abort.signal);
          } while (result.status === "queued" || result.status === "running");
        } catch (cause) {
          if (cause instanceof ApiClientError && cause.responseStatus === 404) {
            part.resumeJobId = undefined;
            await persist(current, access);
          }
          throw cause;
        }
        if (result.status !== "completed" || !result.payload) {
          part.resumeJobId = undefined;
          await persist(current, access);
          throw new Error(result.error?.detail || t("analysis_failed"));
        }
        const report = record(result.payload.report);
        if (typeof report.session_id !== "string" || !report.session_id) {
          part.resumeJobId = undefined;
          await persist(current, access);
          throw new Error(t("analysis_failed"));
        }
        part.reportId = report.session_id;
        part.resumeJobId = undefined;
        await persist(current, access);
        if (mounted.current) setReports(items => ({ ...items, [part.reportId!]: result.payload! }));
      }));
    }).finally(() => { resumeInFlight.current = false; });
  };

  if (!session) return <section className={styles.page} data-testid="rehearsal-screen">
    <header><p className={styles.eyebrow}>{t("eyebrow")}</p><h1>{t("title")}</h1><p>{t("body")}</p></header>
    {error && <p role="alert">{error}{error === translate("primary_setup.practice_only_tutor") && <> <Link to="/settings">{translate("settings.title")}</Link></>}</p>}
    <div className={styles.card}>
      <label>{t("learner")}<input data-testid="rehearsal-speaker" value={speaker} onChange={event => updateDraft({ speakerId: event.target.value })} /></label>
      <label>{t("language")}<select data-testid="rehearsal-language" value={language} onChange={event => { setLanguage(event.target.value as RehearsalLanguage); updateDraft({ learningLanguage: event.target.value, learningLanguageLabel: event.target.value === "it" ? "Italiano" : "English" }); }}><option value="en">English</option><option value="it">Italiano</option></select></label>
      <label>{t("goal")}<select data-testid="rehearsal-goal" value={goal} onChange={event => { setGoal(event.target.value as CefrLevel); updateDraft({ cefrLevel: event.target.value as CefrLevel }); }}>{["B1", "B2", "C1"].map(level => <option key={level}>{level}</option>)}</select></label>
      <p>{t("outline")}</p><p>{t("scope")}</p>
      {!runtime.data?.configured && !practiceOnly && <Link to="/runtime-setup">{t("configure")}</Link>}
      {!microphoneSetupPassed && <p>{translate("speak.microphone_setup_required")} <Link to="/runtime-setup#runtime-setup-microphone">{translate("runtime_setup.setup_guide_check_microphone")}</Link></p>}
      <button data-testid="rehearsal-create" disabled={busy || !speaker.trim() || (!runtime.data?.configured && !practiceOnly) || !settings.data || !microphoneSetupPassed} onClick={start}>{t("create")}</button>
    </div>
    <h2>{t("saved")}</h2>
    {saved.length === 0 && <p>{t("empty")}</p>}
    {saved.map(item => <div className={styles.saved} key={item.id}>
      <button disabled={busy} onClick={() => operate(() => open(item))}>{item.language.toUpperCase()} · {item.goal} · {item.speaker} · {new Date(item.createdAt).toLocaleString(locale)} · {item.parts.filter(part => part.recorded).length}/{item.parts.length}</button>
      <button disabled={busy} onClick={() => deleteId === item.id ? operate(async () => { await deleteRehearsal(item); setSaved(items => items.filter(value => value.id !== item.id)); setDeleteId(""); }) : setDeleteId(item.id)}>{deleteId === item.id ? t("confirm_delete") : t("delete")}</button>
    </div>)}
  </section>;

  const recorded = session.parts.filter(part => part.recorded).length;
  const consentPartIndex = session.parts.findIndex(part => !part.reportId && !part.jobId);
  const practiceRoute = practiceOnly || sharingQuery.data?.analysis?.provider === "chatgpt_handoff";
  const selectedAnalysis = sharingQuery.data?.available ? sharingQuery.data.analysis : null;
  const savedPracticeResults = session.runtime.provider === "chatgpt_handoff" &&
    session.parts.every(part => Boolean(part.reportId));
  return <section className={styles.page} data-testid="rehearsal-screen">
    <header><p className={styles.eyebrow}>{session.language.toUpperCase()} · {t("goal")} {session.goal} · {session.speaker}</p><h1>{t("title")}</h1>
      <p>{practiceRoute || savedPracticeResults
        ? translate("runtime_setup.setup_guide_ai_practice_only")
        : t("feedback_model", { provider: selectedAnalysis?.provider || session.runtime.provider,
          model: selectedAnalysis?.model || session.runtime.model })}</p>
      <p>{t("saved_notice")}</p><progress value={recorded} max={session.parts.length} aria-label={t("parts_saved")} /> <span>{recorded}/{session.parts.length} {t("parts_saved")}</span>
    </header>
    {error && error !== "review_limit" && <p role="alert">{error}
      {error === translate("review.resume_running") && resumeConflict?.routeLabel && <> {resumeConflict.routeLabel}</>}
      {error === translate("primary_setup.practice_only_tutor") && <> <Link to="/settings">{translate("settings.title")}</Link></>}</p>}
    {busy && !openingReports && <p role="status">{status || t("saving")}</p>}
    {busy && status && <button data-testid="rehearsal-pause-analysis" onClick={() => controller.current?.abort()}>{t("pause_analysis")}</button>}
    {(session.phase === "ready" || session.phase === "preparation") && <div className={styles.card}>
      <h2>{t("prepare")}</h2><ol>{session.parts.map(part => <li key={part.id}>{part.prompt} <strong>{clockText(part.durationSec)}</strong></li>)}</ol>
      {session.phase === "ready" ? <button data-testid="rehearsal-prepare" disabled={busy} onClick={() => operate(() => persist({ ...session, phase: "preparation", preparationEndsAt: Date.now() + session.preparationSec * 1000 }))}>{t("start_preparation", { minutes: session.preparationSec / 60 })}</button>
        : <><p className={styles.clock} role="timer" data-testid="rehearsal-preparation-clock">{clockText(remaining)}</p><button data-testid="rehearsal-speak" disabled={busy} onClick={() => operate(() => persist({ ...session, phase: "speaking" }))}>{remaining === 0 ? t("begin_speaking") : t("finish_preparation")}</button></>}
    </div>}
    {session.phase === "speaking" && currentPart && <div className={styles.card}>
      <h2>{t("part", { number: index + 1, total: session.parts.length })} · {clockText(currentPart.durationSec)}</h2><p className={styles.prompt}>{currentPart.prompt}</p><p>{t("record_help")}</p>
      <fieldset disabled={busy}><RecorderPanel onMicrophoneStatusChange={setMicrophoneStatus} key={`${session.id}-${index}`} canRemove={false} inputMode="record" onRecordingActiveChange={setRecordingActive} allowUpload={false} maxSeconds={currentPart.durationSec}
        microphoneSetupPassed={microphoneSetupPassed} microphoneDeviceId={microphoneDeviceId} microphoneVoiceProcessing={microphoneVoiceProcessing}
        onSetupMicrophone={() => navigate("/runtime-setup#runtime-setup-microphone")}
        onInputModeChange={() => undefined} onFileSelected={(next, duration) => { setFile(next); setFileDurationSec(duration ?? null); }}
        onRemove={() => { setFile(null); setFileDurationSec(null); }} previewUrl={preview}
        showReadyCheckpoint={Boolean(file && isReviewableTake(fileDurationSec ?? 0))} statusMessage={t("record_help")} statusTone="info" translate={translate} /></fieldset>
      {file && !isReviewableTake(fileDurationSec ?? 0) ? <p role="status">{translate("speak.recording_too_short")}</p> : null}
      <button data-testid="rehearsal-save-part" disabled={busy || recordingActive || !file || !isReviewableTake(fileDurationSec ?? 0)} onClick={saveRecording}>{t("save_part")}</button>
    </div>}
    {session.phase === "review" && <>
      <SharingSummary route={sharingQuery.data} locale={locale}
          jobError={error} reports={Object.values(reports).map(payload => payload.report)} />
      <div className={styles.card}><h2>{t("review")}</h2><p>{t(practiceRoute || savedPracticeResults ? "practice_review_body" : "review_body")}</p>
        {requiresFreshTutorConsent(sharingQuery.data) && session.parts.some(part => !part.reportId) &&
          <p>{t("feedback_parts_remaining", { done: session.parts.filter(part => part.reportId).length,
            total: session.parts.length })}</p>}
        {session.parts.some(part => !part.reportId) && <button data-testid="rehearsal-analyse" disabled={busy || (!sharingQuery.data?.available && !session.parts.some(part => !part.reportId && (part.jobId || part.assessmentRequestId)))} onClick={() => analyse()}>{t(practiceRoute ? "transcribe" : "analyse")}</button>}
        {cloudConsentPending && <section data-testid="rehearsal-cloud-tutor-consent" style={{ display: "grid", gap: "0.75rem" }}>
          <h3>{translate("tutor.consent_title")}</h3>
          {consentPartIndex >= 0 && <p>{t("part", { number: consentPartIndex + 1, total: session.parts.length })}</p>}
          <CloudConsentDetails route={sharingQuery.data} locale={locale} />
          <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
            <button onClick={() => {
              const route = sharingQuery.data;
              if (!route?.available) return;
              if (route.fingerprint === cloudConsentTarget.current?.fingerprint) rememberCloudConsent(route);
              analyse(true);
            }}>{translate("tutor.consent_confirm")}</button>
            <button onClick={() => { cloudConsentTarget.current = null; setCloudConsentPending(false); }}>{translate("tutor.consent_cancel")}</button>
          </div>
        </section>}
      </div>
      {session.parts.map((part, i) => {
        const loadedReport = Boolean(reports[part.reportId || ""]?.report);
        const payload = record(reports[part.reportId || ""]);
        const report = record(payload.report);
        const savedProvider = record(report.input).provider;
        const practiceResults = (typeof savedProvider === "string" ? savedProvider : session.runtime.provider) === "chatgpt_handoff";
        const transcript = [payload.transcript_full, payload.transcript_preview, report.transcript_preview]
          .find((value): value is string => typeof value === "string" && Boolean(value.trim()))?.trim() ?? "";
        const metrics = record(report.metrics); const coaching = record(report.coaching);
        const scores = record(report.scores); const warnings = Array.isArray(report.warnings) ? report.warnings : [];
        const paidFailure = warnings.some(warning => ["paid_tutor_output_limit", "paid_tutor_invalid_answer",
          "paid_tutor_format_unsupported"].includes(String(warning))) ||
          (warnings.includes("llm_unavailable") && failedPaidTutorRequest(report));
        const eligibility = reviewEligibilityState({ report });
        const assessable = eligibility === "assessable";
        const eligibilityMessage = eligibility === "insufficient_speech" ? "review.insufficient_speech"
          : eligibility === "invalid_content" ? "review.eligibility_invalid" : "review.eligibility_unverified";
        const selected = selectReviewSummary({ payload, reportId: part.reportId || "", transcript,
          band: "", scoreOverall: null, summary: "" });
        const compact = selected.compactReport;
        const coachingSummary = visibleCoachingText(compact?.summary, selected.coachSummary);
        const nextStep = visibleCoachingText(compact?.nextStep, selected.nextFocus);
        const fullSummary = visibleCoachingText(compact?.summaryFull, selected.legacyFullText?.coachSummary || "");
        const fullNextStep = visibleCoachingText(compact?.nextStepFull, selected.legacyFullText?.nextFocus || "");
        const feedbackLanguage = compact?.feedbackLanguage || "";
        const practiceLanguage = compact?.practiceLanguage || "";
        const compactFixes = compact?.fixes || [];
        const hasVisibleCoaching = Boolean(coachingSummary || nextStep || compactFixes.length);
        const showMissingSummary = !selected.tutorReport && !compact && !coachingSummary &&
          ![coaching.summary, coaching.coach_summary].some(value => typeof value === "string" && value.trim());
        return <article className={styles.card} data-testid={`rehearsal-result-${i}`} key={part.id}>
          <h3>{t("part", { number: i + 1, total: session.parts.length })} · {clockText(part.durationSec)}</h3><p>{part.prompt}</p>
          <RehearsalAudio session={session} index={i} label={t("playback")} unavailable={t("audio_missing")} downloadLabel={translate("speak.download_recording")} />
          {part.reportId ? <>
            <dl className={styles.metrics}>{[["duration", metrics.duration_sec], ["wpm", metrics.wpm],
              ...(practiceResults ? [] : [["score", assessable ? scores.final : null]])].map(([label, value]) => <div key={String(label)}><dt>{t(String(label))}</dt><dd>{typeof value === "number" && Number.isFinite(value) ? label === "score" ? formatDisplayedScore(value, locale) : value.toFixed(1) : "—"}</dd></div>)}</dl>
            {!loadedReport && reportLoadStates[part.reportId] === "failed" && <p role="status" data-testid={`rehearsal-report-missing-${i}`}>{t(practiceResults ? "practice_report_missing" : "report_missing")}</p>}
            {!loadedReport && reportLoadStates[part.reportId] !== "failed" && <p data-testid={`rehearsal-report-loading-${i}`}>{t(practiceResults ? "practice_report_loading" : "report_loading")}</p>}
            {loadedReport && practiceResults && <div data-testid={`rehearsal-transcript-${i}`}>
              <h4>{translate("review.transcript_title")}</h4>
              <p style={{ whiteSpace: "pre-wrap" }}>{transcript || t("transcript_missing")}</p>
            </div>}
            {loadedReport && !practiceResults && !assessable && <p role="status" data-testid={`rehearsal-ineligible-${i}`}>{translate(eligibilityMessage)}</p>}
            {!practiceResults && assessable && (!report.rubric || warnings.includes("coaching_unavailable")) && <p>{translate("review.general_practice_tips")}</p>}
            {warnings.includes("transcript_uncertain") && <p>{translate("review.transcript_uncertain")}</p>}
            {warnings.includes("llm_context_too_long") && <p role="status" data-testid={`rehearsal-context-too-long-${i}`}>{translate("review.warning_codes.llm_context_too_long")}</p>}
            {loadedReport && paidFailure && <WarningsPanel warnings={warnings.filter((warning): warning is string => typeof warning === "string")}
              report={report} requiresHumanReview={false} locale={locale} translate={translate} />}
            {!practiceResults && assessable && hasVisibleCoaching && hasModelGeneratedFeedback(report, "coaching") &&
              <p style={{ fontWeight: 600 }}>{translate("age_gate.ai_label")}</p>}
            {!practiceResults && (assessable || paidFailure) && (coachingSummary || showMissingSummary) &&
              <p lang={compact?.summary ? feedbackLanguage : undefined} data-testid={`rehearsal-coaching-summary-${i}`}>{coachingSummary || t("report_missing")}</p>}
            {!practiceResults && compact && <CompactFixList fixes={compactFixes} practiceLanguage={practiceLanguage}
              feedbackLanguage={feedbackLanguage} translate={translate} testId={`rehearsal-compact-fixes-${i}`} headingLevel={4} />}
            {!practiceResults && (assessable || paidFailure) && nextStep && <strong lang={compact?.nextStep ? feedbackLanguage : undefined} data-testid={`rehearsal-next-step-${i}`}>{nextStep}</strong>}
            {!practiceResults && (assessable || paidFailure) && (Array.from(fullSummary).length > 160 || Array.from(fullNextStep).length > 160) &&
              <details className={styles.fullFeedback} data-testid={`rehearsal-full-feedback-${i}`}>
              <summary>{translate("review.legacy_full_text")}</summary>
              {Array.from(fullSummary).length > 160 && <p><strong>{translate("review.legacy_full_summary")}</strong> {fullSummary}</p>}
              {Array.from(fullNextStep).length > 160 && <p><strong>{translate("review.legacy_full_focus")}</strong> {fullNextStep}</p>}
            </details>}
            {loadedReport && paidFailure && <button data-testid={`rehearsal-resume-${i}`} disabled={busy}
              onClick={() => resumeSavedPart(i)}>{t("resume_saved_part")}</button>}
            {resumeConflict?.sessionId === session.id && resumeConflict.partId === part.id && resumeConflict.index === i &&
              <button data-testid={`rehearsal-open-running-${i}`} disabled={busy}
              onClick={() => resumeSavedPart(i, false, resumeConflict.jobId)}>{translate("review.open_running_feedback")}</button>}
            {resumeConsent?.index === i && <section data-testid={`rehearsal-resume-consent-${i}`}>
              <h4>{translate("tutor.consent_title")}</h4>
              <p>{t("part", { number: i + 1, total: session.parts.length })}</p>
              <CloudConsentDetails route={resumeConsent.route} locale={locale} />
              <button onClick={() => resumeSavedPart(i, true)}>{translate("tutor.consent_confirm")}</button>
              <button onClick={() => setResumeConsent(null)}>{translate("tutor.consent_cancel")}</button>
            </section>}
            <button data-testid={`rehearsal-retry-${i}`} disabled={busy} onClick={() => operate(async () => { const next = retryPart(session, i); await persist(next); setReports({}); setReportLoadStates({}); setFile(null); })}>{warnings.includes("llm_context_too_long") ? translate("review.record_again") : t("retry")}</button>
          </> : <p>{part.jobId ? t(practiceResults ? "practice_in_progress" : "in_progress") : t(practiceResults ? "practice_awaiting_transcript" : "awaiting_analysis")}</p>}
        </article>;
      })}
    </>}
    <button data-testid="rehearsal-back" disabled={busy || Boolean(file) || recordingActive} onClick={() => { setResumeConflict(null); setSession(null); setError(""); }}>{t("back")}</button>
    {session.phase === "speaking" && <p>{t("leave_notice")}</p>}
    <Link to="/history">{t("history")}</Link>
  </section>;
};
