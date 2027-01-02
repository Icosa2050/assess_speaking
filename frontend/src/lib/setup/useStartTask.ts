import { useCallback, useEffect, useRef, useState } from "react";
import { useBeginLocalTranscription } from "@/components/task/TranscriptionChoice";
import { useNavigate } from "react-router-dom";
import { createTranslator } from "@/lib/i18n";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { useAppStore } from "@/lib/state/appStore";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { DraftStoreError, draftStoreErrorKey, sameDraftAttempt } from "@/lib/state/draftStore";
import { freshAttempt, hasSetupDraft, type SessionDraft } from "@/lib/state/sessionDraft";
import { rememberPracticeLanguage } from "./practiceLanguagePreference";

export const topics = ["trip", "meal", "choice"];

export function preparedTopic(task: SessionDraft) {
  const language = task.learningLanguage;
  if (language !== "en" && language !== "it") return;
  const practice = createTranslator(language);
  return topics.find(id => task.promptId === `task-${id}-${language}` && task.promptText === practice(`task.${id}_question`));
}

export function useStartTask() {
  const navigate = useNavigate();
  const beginLocalTranscription = useBeginLocalTranscription();
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const recovery = useDraftRecovery();
  const draft = useAppStore(s => s.draft);
  const applySetup = useAppStore(s => s.applySetup);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const mounted = useRef(false);
  const unlock = useCallback(() => setBusy(false), []);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      window.removeEventListener("popstate", unlock);
    };
  }, [unlock]);

  function startAgain(source: SessionDraft) {
    if (recovery.hasUnsentTake) return recovery.manageDrafts();
    // Options can change the exercise in memory without changing its session ID.
    const changed = draft.sessionId !== source.sessionId || draft.durationSec !== source.durationSec ||
      draft.cefrLevel !== source.cefrLevel || draft.promptText !== source.promptText || draft.learningLanguage !== source.learningLanguage;
    const saved = recovery.findLearner(draft.speakerId);
    const replacing = hasSetupDraft(draft) && changed && !sameDraftAttempt(saved ?? null, draft) &&
      (!saved || saved !== recovery.findLearner(source.speakerId));
    return start(freshAttempt(source), undefined, { replaceDraft: replacing });
  }

  async function start(source: SessionDraft, onSaved?: () => void, { fresh = false, replaceDraft = false } = {}) {
    const task = fresh ? freshAttempt(source) : source;
    const previous = recovery.findLearner(task.speakerId);
    if (previous?.take) return recovery.manageDrafts();
    let leaving = false;
    setBusy(true);
    setError("");
    try {
      if (replaceDraft && !await confirmLocalDraft(t("draft.replace_setup_confirm", { learner: draft.speakerId }))) return;
      if (previous && !sameDraftAttempt(previous, source)) {
        if (!await confirmLocalDraft(t("draft.replace_setup_confirm", { learner: task.speakerId }))) return;
        await recovery.replaceSetup(task, previous);
      } else {
        try { await recovery.saveSetup(task); }
        catch (reason) {
          // A full disk need not prevent recording in memory and exporting a copy.
          if (!(reason instanceof DraftStoreError && reason.kind === "disk_full")) throw reason;
          recovery.clearError();
        }
      }
      if (!mounted.current) return;
      onSaved?.();
      applySetup(task);
      beginLocalTranscription();
      rememberPracticeLanguage(task.learningLanguage);
      navigate("/speak", { state: { startTask: Date.now() } });
      leaving = true;
      // Back before Speak renders can leave this same task mounted.
      window.addEventListener("popstate", unlock, { once: true });
    } catch (reason) {
      setError(reason instanceof DraftStoreError ? draftStoreErrorKey(reason.kind) : "draft.storage_error");
    } finally {
      // A second click before Speak mounts would push the same route twice.
      if (!leaving) setBusy(false);
    }
  }

  return { start, startAgain, busy, error, setError };
}
