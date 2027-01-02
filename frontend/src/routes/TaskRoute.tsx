import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/Button";
import { Icon } from "@/components/ui/Icon";
import { apiClient } from "@/lib/api/client";
import { createTranslator, uiLocaleNativeName } from "@/lib/i18n";
import { queryKeys } from "@/lib/query/queryClient";
import { MIN_REVIEW_SECONDS } from "@/lib/recordingPolicy";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { draftThemeLabel, promptTooLong, themeEntryId } from "@/lib/setup/sessionSetupContent";
import { initialPracticeLanguage, rememberPracticeLanguage } from "@/lib/setup/practiceLanguagePreference";
import { useAppStore } from "@/lib/state/appStore";
import { useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { DraftStoreError, draftStoreErrorKey, normalizedLearner, sameDraftAttempt } from "@/lib/state/draftStore";
import { buildSessionDraft, createDraftSessionId, freshAttempt, CEFR_LEVELS, DURATION_OPTIONS, hasSetupDraft, type SessionDraft } from "@/lib/state/sessionDraft";
import styles from "./TaskRoute.module.css";

const languages = ["en", "it"] as const;
const topics = ["trip", "meal", "choice"];
const clock = (seconds: number) => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
const defaultNameKey = "vostavo.default-learner.v1";

// Only remember the generated default. Custom names belong to the draft and history.
function defaultName(fallback: string, remember = false) {
  try {
    const stored = localStorage.getItem(defaultNameKey);
    if (stored) return stored;
    if (remember) localStorage.setItem(defaultNameKey, fallback);
  } catch { /* The draft still keeps its name. */ }
  return fallback;
}

export default function TaskRoute() {
  const { key, pathname } = useLocation();
  const pending = useAppStore(s => s.retryRestorePending);
  const assessment = useAppStore(s => s.recording.assessmentState);
  const report = useAppStore(s => s.review.reportId);
  const recovery = useDraftRecovery();
  const held = recovery.hasUnsentTake || pending;
  // Leaving Speak releases the browser-only file. Its old audio path cannot resume submission.
  const unfinished = assessment === "queued" || assessment === "running" ||
    (assessment === "uncertain" && recovery.supported);
  const mode = held || unfinished ? "resume" : assessment === "idle" && !report ? "continue" : "fresh";
  // Recovery may navigate to the same URL. Reset the whole form, including open options.
  return <TaskContent key={key} pathname={pathname} mode={mode} />;
}

function TaskContent({ pathname, mode }: { pathname: string; mode: "resume" | "fresh" | "continue" }) {
  const library = pathname === "/library";
  const navigate = useNavigate();
  const locale = useAppStore(s => s.preferences.uiLocale);
  const t = createTranslator(locale);
  const draft = useAppStore(s => s.draft);
  const updateDraft = useAppStore(s => s.updateDraft);
  const applySetup = useAppStore(s => s.applySetup);
  const setPage = useAppStore(s => s.setCurrentPage);
  const recovery = useDraftRecovery();
  const history = useQuery({ queryKey: queryKeys.history, queryFn: () => apiClient.getHistory() });
  const latest = history.data?.items.filter(row => row.speaker_id?.trim())
    .sort((a, b) => Date.parse(b.timestamp) - Date.parse(a.timestamp))[0];
  const lastDraft = [...recovery.drafts].sort((a, b) => b.updatedAt - a.updatedAt)[0];
  const recent = lastDraft && (!latest || lastDraft.updatedAt > Date.parse(latest.timestamp))
    ? lastDraft.setup.speakerId : latest?.speaker_id;
  const learner = draft.speakerId.trim() || recent || defaultName(t("task.learner"));
  const [language, setLanguage] = useState(() => initialPracticeLanguage(languages, draft.learningLanguage));
  const [custom, setCustom] = useState(false);
  const [editing, setEditing] = useState(false);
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
  const held = mode === "resume";
  const code = language === "it" ? "it" : "en";
  const practice = createTranslator(code);
  useEffect(() => setPage(library ? "library" : pathname === "/" ? "home" : "setup"), [library, pathname, setPage]);

  function exercise(lang: typeof code, topic: string, question?: string) {
    const text = createTranslator(lang);
    const id = question ? themeEntryId({ title: question, level: draft.cefrLevel }, 8) : topic;
    return buildSessionDraft({
      speakerId: learner, cefrLevel: draft.cefrLevel, durationSec: draft.durationSec,
      learningLanguage: lang, learningLanguageLabel: uiLocaleNativeName(lang),
      themeId: id, themeLabel: question ? draftThemeLabel(question) : text(`task.${topic}`), promptId: `task-${id}-${lang}`,
      promptText: question || text(`task.${topic}_question`),
      taskFamily: topic === "trip" ? "travel_narrative" : question ? "free_monologue" : "personal_experience",
    });
  }
  const task = hasSetupDraft(draft) && draft.learningLanguage === code ? draft : exercise(code, "trip");
  const prepared = topics.find(id => task.promptId === `task-${id}-${code}` && task.promptText === practice(`task.${id}_question`));
  function choose(next: SessionDraft) {
    if (held) return;
    if (!draft.speakerId && !recent) defaultName(t("task.learner"), true);
    if (mode === "fresh") applySetup(freshAttempt(next));
    else updateDraft(next);
    setLanguage(next.learningLanguage);
    if (library) navigate("/session-setup");
  }

  async function start() {
    const next = mode === "fresh" ? freshAttempt(task) : task;
    const previous = recovery.findLearner(task.speakerId);
    if (previous?.take) return recovery.manageDrafts();
    let leaving = false;
    setBusy(true);
    setError("");
    try {
      // Compare the exercise before assigning a new attempt identity.
      if (previous && !sameDraftAttempt(previous, task)) {
        if (!await confirmLocalDraft(t("draft.replace_setup_confirm", { learner: task.speakerId }))) return;
        await recovery.replaceSetup(next, previous);
      } else await recovery.saveSetup(next);
      if (!mounted.current) return;
      if (!draft.speakerId && !recent) defaultName(t("task.learner"), true);
      applySetup(next);
      rememberPracticeLanguage(code);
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

  const manage = recovery.supported && (recovery.hasStoredEntries || recovery.error) &&
    <Button variant="quiet" disabled={busy} onClick={recovery.manageDrafts}>{t("draft.manage_saved")}</Button>;
  const resume = <div className={styles.row}>
    <Button data-testid="task.resume" variant="primary" onClick={() => navigate("/speak")}>{t("home.resume")}</Button>
    {manage}
  </div>;
  const picker = <div className={styles.row} data-testid="task.language">{languages.map(lang =>
    <Button size="large" key={lang} disabled={busy} data-testid={`task.${lang}`} lang={lang} aria-pressed={library ? code === lang : undefined}
      variant={library && code === lang ? "primary" : "secondary"}
      onClick={() => library ? setLanguage(lang) : choose(exercise(lang, "trip"))}>{uiLocaleNativeName(lang)}</Button>)}</div>;

  if (held && !library) return <section className="reading">
    <h2>{t("draft.resume_title")}</h2>{resume}
  </section>;
  if (!draft.speakerId && history.isPending) return <p role="status">{t("shell.loading")}</p>;
  if (!draft.speakerId && !history.data) return <section className="reading">
    <p role="alert">{t("task.history_error")}</p>
    <div className={styles.row}>
      <Button onClick={() => void history.refetch()}>{t("first_run.check_again")}</Button>
      <Button onClick={() => updateDraft({ speakerId: defaultName(t("task.learner"), true) })}>{t("task.without_history")}</Button>
    </div>
  </section>;
  if (library && custom) return <form className="reading" onSubmit={event => {
    event.preventDefault();
    const question = String(new FormData(event.currentTarget).get("question")).trim();
    if (!question) return setError("setup.error_theme");
    if (promptTooLong(question)) return setError("task.question_too_long");
    choose(exercise(code, "custom", question));
  }}>
    <h2>{t("setup.custom_theme")}</h2>
    <label>{t("task.question")} · {uiLocaleNativeName(code)}<input name="question" lang={code} /></label>
    {error && <p role="alert">{t(error)}</p>}
    <div className={styles.row}><Button type="submit" variant="primary">{t("task.use")}</Button>
      <Button onClick={() => { setCustom(false); setError(""); }}>{t("common.cancel")}</Button></div>
  </form>;
  if (library) return <section className="reading">
    <h2>{t("task.topics")}</h2>
    {held && resume}
    {picker}
    {topics.map(id => <button key={id} className={styles.topic} disabled={held} onClick={() => choose(exercise(code, id))}>
      <strong>{t(`task.${id}`)}</strong><span lang={code}>{practice(`task.${id}_question`)}</span>
    </button>)}
    {!held && <><Button onClick={() => setCustom(true)}>{t("task.write")}</Button>
      <Link to="/rehearsal">{t("rehearsal.title")}</Link></>}
  </section>;
  if (!language) return <section className="reading">
    <h2>{t("task.language")}</h2><p>{t("task.change_language")}</p>{picker}
  </section>;

  return <section className="reading">
    <strong><span lang={code}>{uiLocaleNativeName(code)}</span> · {task.cefrLevel} · {clock(task.durationSec)}</strong>
    <h2 data-testid="task.prompt" lang={code}>{task.promptText}</h2>
    {prepared && locale !== code && <details><summary data-testid="task.meaning">{t("task.meaning")}</summary>
      <p data-testid="task.translation" lang={locale}>{t(`task.${prepared}_question`)}</p></details>}
    <p>{t(`task.${prepared ?? "custom"}_aim`)}</p>
    <div className="accentPanel">
      <strong>{t("task.target", { minimum: MIN_REVIEW_SECONDS, goal: task.durationSec })}</strong>
      {error && <p role="alert">{t(error)}</p>}
      {manage}
      <Button size="large" data-testid="task.start" variant="primary" disabled={editing || busy}
        onClick={start}><Icon name="microphone" size={18} />{t("task.start")}</Button>
    </div>
    <details inert={busy} open={editing} onToggle={event => setEditing(event.currentTarget.open)}>
      <summary data-testid="task.options">{t("task.options")}</summary>
      {editing && <Options task={task} onClose={changes => {
        if (changes) choose({ ...task, ...changes });
        setEditing(false);
      }} />}
    </details>
  </section>;
}

function Options({ task, onClose }: { task: SessionDraft; onClose: (changes?: Partial<SessionDraft>) => void }) {
  const t = createTranslator(useAppStore(s => s.preferences.uiLocale));
  const [name, setName] = useState(task.speakerId);
  const [invalid, setInvalid] = useState(false);
  return <form onSubmit={event => {
    event.preventDefault();
    if (!name.trim()) return setInvalid(true);
    const form = new FormData(event.currentTarget);
    const cefrLevel = form.get("level") as SessionDraft["cefrLevel"];
    const durationSec = Number(form.get("time")) as SessionDraft["durationSec"];
    if (name.trim() === task.speakerId && cefrLevel === task.cefrLevel && durationSec === task.durationSec) return onClose();
    const different = normalizedLearner(name) !== normalizedLearner(task.speakerId);
    onClose({ speakerId: name.trim(), cefrLevel, durationSec,
      ...(different ? { sessionId: createDraftSessionId(), labelInput: "" } : {}) });
  }}>
    <Link to="/library">{t("task.change")}</Link>
    <label>{t("setup.speaker_id")}<input value={name} maxLength={64} data-testid="setup.speaker_id"
      onChange={event => { setName(event.target.value); setInvalid(false); }} /></label>
    {invalid && <p role="alert">{t("setup.error_speaker_id")}</p>}
    {name.trim() && normalizedLearner(name) !== normalizedLearner(task.speakerId) && <p>{t("task.new_name")}</p>}
    <div className={styles.row}>
      <label>{t("setup.duration")}<select name="time" data-testid="setup.duration" defaultValue={task.durationSec}>
        {Array.from(new Set([...DURATION_OPTIONS, task.durationSec])).map(n => <option value={n} key={n}>{clock(n)}</option>)}
      </select></label>
      <label>{t("setup.cefr")}<select name="level" data-testid="setup.cefr" defaultValue={task.cefrLevel}>
        {CEFR_LEVELS.map(level => <option key={level}>{level}</option>)}
      </select></label>
    </div>
    <div className={styles.row}><Button type="submit" variant="primary">{t("task.apply")}</Button>
      <Button onClick={() => onClose()}>{t("common.cancel")}</Button></div>
  </form>;
}
