import { FeedbackProvider, FeedbackStrip } from "@/components/speak/TakeFeedback";
import { Fragment, lazy, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { applyAppearance, systemPrefersDark } from "@/lib/state/appearance";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";

import { SavedLocale } from "@/components/shell/SavedLocale";
import { AppShell } from "@/components/shell/AppShell";
import { LocalDraftConfirmation } from "@/components/ui/LocalDraftConfirmation";
import { apiClient } from "@/lib/api/client";
import { createTranslator, resolveUiLocale } from "@/lib/i18n";
import { INTERNAL_V5, isPracticePath } from "@/lib/navigation";
import { queryKeys } from "@/lib/query/queryClient";
import { AppStoreProvider, useAppStore, useAppStoreApi } from "@/lib/state/appStore";
import { canApplyMode, isRecording, useMenuHidden, useRecordingNavigation, useTakeGuard, useTakeState } from "@/lib/setup/useTakeGuard";
import { DraftRecoveryProvider, useDraftRecovery } from "@/lib/state/DraftRecoveryProvider";
import { hasSetupDraft } from "@/lib/state/sessionDraft";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { readDesktopRuntimeBridge } from "@/lib/runtime/desktopBridge";
import { useWhisperDownloadCompletion } from "@/lib/setup/useWhisperModelDownload";
import { LOCAL_TUTOR_ENABLED, isLocalTutorConnection } from "@/lib/setup/tutorCapabilities";
import { clearAgeBand, mayUseAccountRoutes, readAgeBand, saveAgeBand, type AgeBand } from "@/lib/setup/ageGate";
import { HomeRoute } from "@/routes/HomeRoute";

const TaskRoute = lazy(() => import("@/routes/TaskRoute"));
const RehearsalRoute = lazy(() => import("@/routes/RehearsalRoute").then(module => ({ default: module.RehearsalRoute })));
const GuideRoute = lazy(() => import("@/routes/GuideRoute").then(module => ({ default: module.GuideRoute })));
const Recordings = lazy(() => import("@/components/speak/SavedTake").then(module => ({ default: module.Recordings })));
const HistoryRoute = lazy(() => import("@/routes/HistoryRoute").then(module => ({ default: module.HistoryRoute })));
const LibraryRoute = lazy(() => import("@/routes/LibraryRoute").then(module => ({ default: module.LibraryRoute })));
const ReviewRoute = lazy(() => import("@/routes/ReviewRoute").then(module => ({ default: module.ReviewRoute })));
const SessionSetupRoute = lazy(() => import("@/routes/SessionSetupRoute").then(module => ({ default: module.SessionSetupRoute })));
const SettingsRoute = lazy(() => import("@/routes/SettingsRoute").then(module => ({ default: module.SettingsRoute })));
const SpeakRoute = lazy(() => import("@/routes/SpeakRoute").then(module => ({ default: module.SpeakRoute })));
const SetupRoute = lazy(() => import("@/routes/SetupRoute").then(module => ({ default: module.SetupRoute })));

type AppRouteDefinition = {
  path: string;
  navKey: string;
  titleKey: string;
  bodyKey: string;
};

type LocalizedRoute = {
  path: string;
  navLabel: string;
  title: string;
  body: string;
};

const routeDefinitions: AppRouteDefinition[] = [
  { path: "/", navKey: "nav.home", titleKey: "home.title", bodyKey: "home.body" },
  {
    path: "/runtime-setup",
    navKey: "home.runtime_setup_button",
    titleKey: "runtime_setup.title",
    bodyKey: "runtime_setup.body",
  },
  { path: "/session-setup", navKey: "nav.setup", titleKey: "setup.title", bodyKey: "setup.body" },
  { path: "/speak", navKey: "nav.speak", titleKey: "speak.title", bodyKey: "speak.body" },
  { path: "/rehearsal", navKey: "rehearsal.title", titleKey: "rehearsal.title", bodyKey: "rehearsal.body" },
  { path: "/review", navKey: "nav.review", titleKey: "review.title", bodyKey: "review.body" },
  { path: "/history", navKey: "nav.history", titleKey: "history.title", bodyKey: "history.body" },
  { path: "/library", navKey: "nav.library", titleKey: "library.title", bodyKey: "library.body" },
  { path: "/guide", navKey: "nav.guide", titleKey: "guide.title", bodyKey: "guide.body" },
  { path: "/settings", navKey: "nav.settings", titleKey: "settings.title", bodyKey: "settings.body" },
];

const FeedbackScope = INTERNAL_V5 ? FeedbackProvider : Fragment;

export const AppFrame = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const appearance = useAppStore((state) => state.preferences.appearance);
  const palette = useAppStore((state) => state.preferences.palette);
  useLayoutEffect(() => {
    document.documentElement.dataset.palette = palette;
  }, [palette]);
  const store = useAppStoreApi();
  useTakeGuard(false, useDraftRecovery().hasUnsentTake);
  const phase = useTakeState();
  const menuHidden = useMenuHidden();
  const unrestrictedMode = useRef<"openrouter" | "chatgpt_handoff" | undefined>(undefined);
  const [localTutorNotice, setLocalTutorNotice] = useState(false);
  const runtimeSettings = useQuery({ queryKey: ["runtime", "settings"], queryFn: () => apiClient.getRuntimeSettings() });
  const cleanup = useMutation({
    mutationFn: () => apiClient.retryKeyCleanup(),
    onSuccess: async () => { await runtimeSettings.refetch(); },
  });
  // A PATCH is authoritative even if the following GET fails while the take is busy.
  // The next successful settings read replaces the marked cache entry.
  const cached = runtimeSettings.data;
  const current = (runtimeSettings.isSuccess && !runtimeSettings.isFetching) || (cached && "acceptedChoice" in cached)
    ? cached : undefined;
  useLayoutEffect(() => {
    if (!current || phase === "busy" || !canApplyMode("chatgpt_handoff")) return;
    const active = current.connections?.find(c => c.connection_id === current.active_connection_id) ??
      current.connections?.find(c => c.is_default);
    const { preferences, setFeedbackMode } = store.getState();
    if (!LOCAL_TUTOR_ENABLED && isLocalTutorConnection(active)) {
      unrestrictedMode.current ??= preferences.feedbackMode;
      if (preferences.feedbackMode !== "chatgpt_handoff") {
        store.setState({ preferences: { ...preferences, feedbackMode: "chatgpt_handoff" } });
      }
      return;
    }
    if (current.tutor_intent !== "local" && !canApplyMode("openrouter")) return;
    const mode = current.tutor_intent === "local" ? "chatgpt_handoff" :
      current.tutor_intent === "tutor" ? "openrouter" : unrestrictedMode.current ?? preferences.feedbackMode;
    if (unrestrictedMode.current !== undefined || preferences.feedbackMode !== mode) setFeedbackMode(mode);
    unrestrictedMode.current = undefined;
  }, [current, phase, store]);
  useEffect(() => {
    if (LOCAL_TUTOR_ENABLED || !current?.connections?.some(isLocalTutorConnection)) return;
    try {
      const noticeKey = "vostavo.local-tutor-migration.v1";
      if (window.localStorage.getItem(noticeKey) !== "shown") {
        window.localStorage.setItem(noticeKey, "shown");
        setLocalTutorNotice(true);
      }
    } catch { setLocalTutorNotice(true); }
  }, [current]);
  useLayoutEffect(() => {
    applyAppearance(appearance, systemPrefersDark());
    if (appearance !== "system" || typeof window.matchMedia !== "function") return;
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const update = () => applyAppearance("system", media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [appearance]);
  const hasReview = useAppStore((state) => Boolean(state.review.reportId));
  const hasDraft = useAppStore((state) => hasSetupDraft(state.draft));
  const fromRoute = typeof location.state?.from === "string" && isPracticePath(location.state.from)
    ? location.state.from
    : null;
  const translate = useMemo(() => createTranslator(locale), [locale]);
  useEffect(() => {
    const desktopWindow = window as Window & { __VOSTAVO_DESKTOP_QUIT_REQUEST__?: (id: number, message: string) => void };
    desktopWindow.__VOSTAVO_DESKTOP_QUIT_REQUEST__ = (id, message) => {
      const options = INTERNAL_V5 && location.pathname === "/speak" ? {
        title: translate("take.quit_title"), accept: translate("take.close"),
        cancel: translate(isRecording() ? "speak.recording_keep_recording" : "take.go_back"),
      } : undefined;
      void confirmLocalDraft(message, undefined, options)
        .then(accepted => readDesktopRuntimeBridge().respondToQuit?.(id, accepted));
    };
    return () => { delete desktopWindow.__VOSTAVO_DESKTOP_QUIT_REQUEST__; };
  }, [location.pathname, translate]);
  // Keep readiness warm for guarded Speak links after a History reload and retry.
  useQuery({ queryKey: queryKeys.runtime, queryFn: () => apiClient.getRuntime() });
  // Whisper downloads keep running after their Setup/Settings route unmounts; refresh readiness when they finish.
  useWhisperDownloadCompletion();

  const localizedRoutes = useMemo<LocalizedRoute[]>(
    () =>
      routeDefinitions.map((route) => ({
        path: route.path,
        navLabel: translate(route.navKey),
        title: translate(route.titleKey),
        body: translate(route.bodyKey),
      })),
    [translate],
  );

  const navGroups = useMemo(
    () => {
      const routeAt = (path: string) => localizedRoutes.find((route) => route.path === path)!;
      const item = (path: string, label = routeAt(path).navLabel, disabled = false) => ({ href: path, label, disabled });
      const contextualPaths = (location.pathname === "/" || location.pathname === "/guide") && fromRoute
        ? [fromRoute]
        : isPracticePath(location.pathname)
        ? location.pathname === "/runtime-setup"
          ? ["/runtime-setup", ...(hasDraft ? ["/speak"] : []), "/rehearsal"]
          : location.pathname === "/session-setup"
            ? ["/session-setup"]
            : location.pathname === "/review"
              ? ["/session-setup", "/review"]
              : ["/session-setup", location.pathname, "/review"]
        : [];
      return [
        {
          id: "primary",
          items: [
            item("/", translate("nav.group_practice")),
            item("/history", translate("nav.group_progress")),
            item("/library"),
          ],
        },
        ...(contextualPaths.length ? [{
          id: "context",
          label: fromRoute && (location.pathname === "/" || location.pathname === "/guide")
            ? translate("nav.return_to_step")
            : translate("nav.current_step"),
          items: contextualPaths.map((path) => {
            const disabled = path === "/review" && path !== location.pathname && !hasReview;
            return { ...item(path, routeAt(path).navLabel, disabled),
              disabledReason: disabled ? translate("review.guard_missing_review") : undefined };
          }),
        }] : []),
        {
          id: "preferences",
          label: translate("nav.preferences"),
          items: [item("/guide", translate("nav.how_scores_work")), item("/settings#your-data", translate("your_data.title")), item("/settings")],
        },
      ];
    },
    [fromRoute, hasDraft, hasReview, localizedRoutes, location.pathname, translate],
  );

  const currentRoute = localizedRoutes.find((route) => route.path === location.pathname) ?? localizedRoutes[0];

  useEffect(() => {
    document.documentElement.lang = resolveUiLocale(locale);
    document.title = currentRoute.title;
  }, [currentRoute.title, locale]);

  return (
    <>
    <LocalDraftConfirmation locale={locale} />
    {runtimeSettings.data?.key_cleanup_pending ? <div role="alert" style={{ padding: "0.75rem 1rem" }}>
      {translate("settings.key_cleanup_pending")}{" "}
      <button type="button" disabled={cleanup.isPending} onClick={() => cleanup.mutate()}>
        {translate("settings.retry_key_cleanup")}
      </button>
    </div> : null}
    {localTutorNotice ? <div role="status" style={{ padding: "0.75rem 1rem" }}>
      {translate("primary_setup.local_tutor_migrated")}{" "}
      {mayUseAccountRoutes(readAgeBand()) ? <button type="button" onClick={() => navigate("/runtime-setup#runtime-setup-connection", {
        state: location.pathname === "/runtime-setup" ? location.state : undefined,
      })}>
        {translate("primary_setup.cloud_tutor_option")}</button> : null}
      {" "}<button type="button" onClick={() => setLocalTutorNotice(false)}>{translate("primary_setup.dismiss_notice")}</button>
    </div> : null}
    <FeedbackScope><Routes>
      <Route
        element={
          <AppShell locale={locale} notice={INTERNAL_V5 && <FeedbackStrip />}
            busy={menuHidden}
            reloadLabel={translate("nav.reload_page")}
            appName={translate("home.title")}
            navAriaLabel={translate("nav.main_navigation")}
            navGroups={navGroups}
            skipLabel={translate("nav.skip_to_content")}
            shellBody={translate("home.body")}
          />
        }
      >
        <Route index element={INTERNAL_V5 ? <TaskRoute /> : <HomeRoute />} />
        <Route path="runtime-setup" element={<SetupRoute />} />
        <Route path="session-setup" element={INTERNAL_V5 ? <TaskRoute /> : <SessionSetupRoute />} />
        <Route path="speak" element={<SpeakRoute />} />
        <Route path="rehearsal" element={<RehearsalRoute />} />
        <Route path="review" element={<ReviewRoute />} />
        <Route path="history" element={INTERNAL_V5 ? <Recordings>{hasTakes => <HistoryRoute hasTakes={hasTakes} />}</Recordings> : <HistoryRoute />} />
        <Route path="library" element={INTERNAL_V5 ? <TaskRoute /> : <LibraryRoute />} />
        <Route path="guide" element={<GuideRoute />} />
        <Route path="settings" element={<SettingsRoute />} />
      </Route>
      <Route
        path="*"
        element={<Navigate replace to="/" />}
      />
    </Routes></FeedbackScope>
    </>
  );
};

export const AppAgeGate = ({ children }: { children: ReactNode }) => {
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const translate = useMemo(() => createTranslator(locale), [locale]);
  const [age, setAge] = useState<AgeBand | null>(() => readAgeBand());
  const [answer, setAnswer] = useState<AgeBand | null>(null);
  useEffect(() => {
    const refresh = () => setAge(readAgeBand());
    window.addEventListener("storage", refresh);
    window.addEventListener("vostavo:age-change", refresh);
    return () => {
      window.removeEventListener("storage", refresh);
      window.removeEventListener("vostavo:age-change", refresh);
    };
  }, []);
  useEffect(() => {
    if (age === "18_plus") return;
    document.documentElement.lang = resolveUiLocale(locale);
    document.title = translate("age_gate.title");
  }, [age, locale, translate]);

  if (age === "18_plus") return <>{children}</>;
  return <main id="main-content" style={{ minHeight: "100dvh", boxSizing: "border-box", display: "grid", placeItems: "center", padding: "clamp(1rem, 4vw, 2rem)", overflowY: "auto" }}>
    <section aria-labelledby="age-gate-title" style={{ width: "min(100%, 30rem)", padding: "1rem", border: "1px solid var(--color-border-decorative)", borderRadius: "8px", background: "var(--color-surface)" }}>
      <h1 id="age-gate-title" style={{ marginTop: 0 }}>{translate("age_gate.title")}</h1>
      {age === "under_18" ? <>
        <p role="status">{translate("age_gate.blocked")}</p>
        <button type="button" onClick={() => { clearAgeBand(); setAnswer(null); }} style={{ font: "inherit", border: 0, background: "none", color: "var(--color-brand)", textDecoration: "underline", cursor: "pointer" }}>
          {translate("age_gate.correct_answer")}
        </button>
      </> : <>
        <p>{translate("age_gate.statement")}</p>
        <fieldset style={{ border: 0, padding: 0, margin: "1rem 0" }}>
          <legend style={{ fontWeight: 700, marginBottom: "0.5rem" }}>{translate("age_gate.question")}</legend>
          {(["under_18", "18_plus"] as const).map((band) => <label key={band} style={{ display: "flex", alignItems: "center", gap: "0.6rem", minHeight: "44px" }}>
            <input type="radio" name="age-band" value={band} checked={answer === band} onChange={() => setAnswer(band)} />
            {translate(band === "under_18" ? "age_gate.under_18" : "age_gate.18_plus")}
          </label>)}
        </fieldset>
        <button type="button" disabled={!answer} onClick={() => { if (answer) saveAgeBand(answer); }} style={{ minHeight: "44px", padding: "0.6rem 1rem", font: "inherit" }}>{translate("age_gate.continue")}</button>
      </>}
    </section>
  </main>;
};

export default function App() {
  useRecordingNavigation(INTERNAL_V5);
  return (
    <AppStoreProvider
      store={undefined}
    >
      <SavedLocale />
      <AppAgeGate><DraftRecoveryProvider><AppFrame /></DraftRecoveryProvider></AppAgeGate>
    </AppStoreProvider>
  );
}
