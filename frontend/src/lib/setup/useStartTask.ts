import { useCallback, useEffect, useRef, useState } from "react";
import { useBeginLocalTranscription } from "@/components/task/TranscriptionChoice";
import { useNavigate } from "react-router-dom";
import { createTranslator } from "@/lib/i18n";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { useAppStore } from "@/lib/state/appStore";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { DraftStoreError, draftStoreErrorKey, sameDraftAttempt } from "@/lib/state/draftStore";
import { freshAttempt, type SessionDraft } from "@/lib/state/sessionDraft";
import { rememberPracticeLanguage } from "./practiceLanguagePreference";

export function useStartTask() {
  const navigate = useNavigate();
  const beginLocalTranscription = useBeginLocalTranscription();
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const recovery = useDraftRecovery();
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

  async function start(source: SessionDraft, onSaved?: () => void, { fresh = false } = {}) {
    const task = fresh ? freshAttempt(source) : source;
    const previous = recovery.findLearner(task.speakerId);
    if (previous?.take) return recovery.manageDrafts();
    let leaving = false;
    setBusy(true);
    setError("");
    try {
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

  return { start, busy, error, setError };
}
