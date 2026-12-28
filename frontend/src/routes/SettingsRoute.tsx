import { useEffect, useMemo, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";

import { SavedConnectionsPanel } from "@/components/settings/SavedConnectionsPanel";
import { Button } from "@/components/ui/Button";
import { JournalPanel } from "@/components/settings/JournalPanel";
import { SupportPanel } from "@/components/settings/SupportPanel";
import { WhisperDiskSpace, WhisperDownloadProgress } from "@/components/setup/WhisperDownloadProgress";
import { apiClient } from "@/lib/api/client";
import { createTranslator, semanticAttributes, SEMANTIC_IDS, uiLocaleNativeName } from "@/lib/i18n";
import { toSavedConnectionRecords } from "@/lib/settings/connectionRepository";
import { queryKeys } from "@/lib/query/queryClient";
import { canRequestTutor, useTutorChoice, refreshTutor, useTutorStatus } from "@/lib/setup/useTutorStatus";
import { buildSetupReadinessRows, canEnterSpeak, otherAccountNotice } from "@/lib/setup/readiness";
import { LOCAL_TUTOR_ENABLED, isLocalTutorConnection } from "@/lib/setup/tutorCapabilities";
import { mayUseAccountRoutes, readAgeBand } from "@/lib/setup/ageGate";
import { displayWhisperCachePath, LOCAL_WHISPER_MODEL, useWhisperModelDownload } from "@/lib/setup/useWhisperModelDownload";
import { DEFAULT_PALETTE, PALETTES } from "@/lib/state/appearance";
import { useAppStore } from "@/lib/state/appStore";
import { SUPPORTED_UI_LOCALES, type UiLocale } from "@/lib/state/sessionDraft";
import tauriConfig from "../../src-tauri/tauri.conf.json";
import styles from "./SettingsRoute.module.css";

const LICENSE_PAGE_CHARS = 24_000;

type SettingsOrigin = "home" | "runtime-setup" | "session-setup" | "speak" | "review" | "library" | "guide" | "history";
type SettingsLocationState = { from?: SettingsOrigin; focusConnectionId?: string; fromSetup?: boolean; saveVerified?: boolean; saveNotice?: "session-only"; connectionNotice?: string; savedSecondary?: boolean };

const cardStyle = {
  display: "grid",
  minWidth: 0,
  gap: "0.875rem",
  padding: "1.25rem",
  border: "1px solid var(--color-border-decorative)",
  borderRadius: "8px",
  backgroundColor: "var(--color-surface)",
  boxShadow: "0 18px 40px var(--color-shadow-ambient)",
} as const;

const actionButtonStyle = {
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  minHeight: "44px",
  padding: "0.75rem 1rem",
  borderRadius: "8px",
  border: "1px solid var(--color-border-control)",
  backgroundColor: "var(--color-surface)",
  color: "var(--color-text)",
  fontWeight: 600,
  font: "inherit",
} as const;

const inputStyle = {
  minHeight: "44px",
  borderRadius: "8px",
  border: "1px solid var(--color-border-control)",
  padding: "0.7rem 0.8rem",
  font: "inherit",
  color: "var(--color-text)",
  backgroundColor: "var(--color-surface)",
} as const;

const returnPathMap: Record<SettingsOrigin, string> = {
  home: "/",
  "runtime-setup": "/runtime-setup",
  "session-setup": "/session-setup",
  speak: "/speak",
  review: "/review",
  history: "/history",
  library: "/library",
  guide: "/guide",
};

export const SettingsRoute = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const queryClient = useQueryClient();
  const locale = useAppStore((state) => state.preferences.uiLocale);
  const preferences = useAppStore((state) => state.preferences);
  const setUiLocale = useAppStore((state) => state.setUiLocale);
  const setPalette = useAppStore((state) => state.setPalette);
  const setAppearance = useAppStore((state) => state.setAppearance);
  const setActiveConnectionId = useAppStore((state) => state.setActiveConnectionId);
  const setSetupComplete = useAppStore((state) => state.setSetupComplete);
  const setCurrentPage = useAppStore((state) => state.setCurrentPage);
  const translate = useMemo(() => createTranslator(locale), [locale]);
  const [selectedConnectionId, setSelectedConnectionId] = useState<string | null>(null);
  const [selectedUiLocale, setSelectedUiLocale] = useState<UiLocale>(locale);
  const selectedWhisperModel = LOCAL_WHISPER_MODEL;
  const [connectionMessage, setConnectionMessage] = useState("");
  const [preferencesMessage, setPreferencesMessage] = useState("");
  const [licensesOpen, setLicensesOpen] = useState(false);
  const [licensesText, setLicensesText] = useState("");
  const [licensesLoading, setLicensesLoading] = useState(false);
  const [licensesError, setLicensesError] = useState(false);
  const [licensesPage, setLicensesPage] = useState(0);
  const [isBusy, setIsBusy] = useState(false);
  const licensesTextRef = useRef<HTMLPreElement>(null);
  const focusedNavigationKey = useRef<string | null>(null);

  const runtimeQuery = useQuery({ queryKey: queryKeys.runtime, queryFn: () => apiClient.getRuntime() });
  const runtimeSettingsQuery = useQuery({ queryKey: ["runtime", "settings"], queryFn: () => apiClient.getRuntimeSettings() });
  const readinessQuery = useTutorStatus({ feedbackMode: preferences.feedbackMode });
  const whisperDownload = useWhisperModelDownload(selectedWhisperModel);
  const whisperStatusQuery = whisperDownload.statusQuery;
  const whisperDownloadView = whisperDownload.view;

  useEffect(() => { setCurrentPage("settings"); }, [setCurrentPage]);
  useEffect(() => {
    if (!runtimeSettingsQuery.data || !(location.state as SettingsLocationState | null)?.fromSetup || focusedNavigationKey.current === location.key) return;
    focusedNavigationKey.current = location.key;
    const heading = document.getElementById("settings-connections-heading");
    heading?.focus();
    heading?.scrollIntoView?.({ block: "start" });
  }, [runtimeSettingsQuery.data, location.key, location.state]);
  useEffect(() => {
    const data = runtimeSettingsQuery.data;
    if (!data) return;
    const nextLocale = data.ui_locale as UiLocale;
    setSelectedUiLocale(nextLocale);
    if (nextLocale && nextLocale !== locale) setUiLocale(nextLocale);
    setSelectedConnectionId((current) => {
      const visible = data.connections.filter((connection) => LOCAL_TUTOR_ENABLED || !isLocalTutorConnection(connection));
      if (current && visible.some((connection) => connection.connection_id === current)) return current;
      const requested = (location.state as SettingsLocationState | null)?.focusConnectionId;
      if (requested && visible.some((connection) => connection.connection_id === requested)) return requested;
      if (visible.some((connection) => connection.connection_id === data.active_connection_id)) return data.active_connection_id;
      return visible.find((connection) => connection.is_default)?.connection_id || visible[0]?.connection_id || "";
    });
  }, [runtimeSettingsQuery.data, setUiLocale, location.state]);

  const connections = useMemo(() => toSavedConnectionRecords((runtimeSettingsQuery.data?.connections ?? [])
    .filter((connection) => LOCAL_TUTOR_ENABLED || !isLocalTutorConnection(connection))), [runtimeSettingsQuery.data?.connections]);
  const requestedConnectionId = (location.state as SettingsLocationState | null)?.focusConnectionId;
  const displayedConnectionId = selectedConnectionId && connections.some((connection) => connection.connectionId === selectedConnectionId)
    ? selectedConnectionId : (
    requestedConnectionId && connections.some((connection) => connection.connectionId === requestedConnectionId)
      ? requestedConnectionId
      : connections.find((connection) => connection.connectionId === runtimeSettingsQuery.data?.active_connection_id)?.connectionId ||
        connections.find((connection) => connection.isDefault)?.connectionId || connections[0]?.connectionId || ""
  );
  const activeConnection = useMemo(() => {
    const data = runtimeSettingsQuery.data;
    return data?.connections.find((connection) => connection.connection_id === data.active_connection_id) ??
      data?.connections.find((connection) => connection.is_default) ?? null;
  }, [runtimeSettingsQuery.data]);
  const choice = useTutorChoice(runtimeSettingsQuery.data?.tutor_revision, runtimeSettingsQuery.data?.tutor_intent, activeConnection);
  useEffect(() => {
    if (runtimeSettingsQuery.data?.active_connection_id) setActiveConnectionId(runtimeSettingsQuery.data.active_connection_id);
    // Setup has already classified the save and its readiness check. Keep that
    // result when returning here, including an unverified saved connection.
    const returned = location.state as SettingsLocationState | null;
    if (returned?.fromSetup && preferences.feedbackMode !== "chatgpt_handoff") {
      if (!readinessQuery.data) return;
      const active = runtimeSettingsQuery.data?.connections.find(c => c.connection_id === runtimeSettingsQuery.data.active_connection_id);
      const savedVerification = returned.focusConnectionId === active?.connection_id ? returned.saveVerified : undefined;
      const tutorReady = canRequestTutor(readinessQuery.data);
      setSetupComplete(Boolean(tutorReady && active?.last_test_status !== "failed" && savedVerification !== false &&
        (preferences.setupComplete || savedVerification === true ||
          active?.provider_metadata.auth === "openrouter-pkce" && active.has_api_key || active?.last_test_status === "passed")));
    } else {
      setSetupComplete(preferences.feedbackMode === "chatgpt_handoff" || Boolean(runtimeQuery.data?.configured) || (runtimeSettingsQuery.data?.connections.length ?? 0) > 0);
    }
  }, [runtimeQuery.data, runtimeSettingsQuery.data, readinessQuery.data, preferences.feedbackMode, preferences.setupComplete, location.state, setActiveConnectionId, setSetupComplete]);

  const runtimeReady = canEnterSpeak(buildSetupReadinessRows({
    readiness: readinessQuery.recording,
    readinessError: readinessQuery.isError && !readinessQuery.recording,
    readinessPending: readinessQuery.isPending && !readinessQuery.recording,
  }));
  const candidateReturnOrigin = (location.state as SettingsLocationState | null)?.from;
  const returnOrigin = candidateReturnOrigin && candidateReturnOrigin in returnPathMap ? candidateReturnOrigin : undefined;
  const returnPath = returnOrigin ? returnPathMap[returnOrigin] : "/";
  const setupNotice = (location.state as SettingsLocationState | null)?.saveNotice === "session-only"
    && connections.some((connection) => connection.connectionId === (location.state as SettingsLocationState).focusConnectionId)
    ? translate("settings.session_only_saved_notice") : "";
  const connectionNotice = (location.state as SettingsLocationState | null)?.connectionNotice || "";
  const secondary = (location.state as SettingsLocationState | null)?.savedSecondary && activeConnection &&
    requestedConnectionId !== activeConnection.connection_id && connections.find(c => c.connectionId === requestedConnectionId);
  const openSetup = (connectionId: string) => navigate(runtimeSettingsQuery.data?.connections.some(c =>
    c.connection_id === connectionId && c.provider_metadata.auth === "openrouter-pkce")
    ? "/runtime-setup#runtime-setup-cloud" : "/runtime-setup#runtime-setup-connection", {
    state: { connectionId, returnTo: "/settings", settingsFrom: returnOrigin, from: returnOrigin },
  });

  const handleInvalidateRuntime = () => refreshTutor(queryClient);
  const handleSavePreferences = async () => {
    setIsBusy(true);
    setPreferencesMessage("");
    try {
      const response = await apiClient.patchRuntimePreferences({
        ui_locale: selectedUiLocale,
      });
      setUiLocale(response.ui_locale as UiLocale);
      setPreferencesMessage(createTranslator(response.ui_locale)("settings.saved"));
      await handleInvalidateRuntime();
    } catch (caught) {
      const detail = caught instanceof Error ? caught.message : String(caught);
      setPreferencesMessage(translate("settings.save_failed", { detail }));
    } finally { setIsBusy(false); }
  };
  const handleSetDefault = async (connectionId: string) => {
    setIsBusy(true);
    setConnectionMessage("");
    try {
      const response = await apiClient.postRuntimeSettingsSetDefault(connectionId);
      setActiveConnectionId(response.active_connection_id);
      setSetupComplete(response.connections.length > 0);
      setSelectedConnectionId(connectionId);
      await handleInvalidateRuntime();
    } catch (caught) {
      const detail = caught instanceof Error ? caught.message : String(caught);
      setConnectionMessage(translate("settings.default_failed", { detail }));
    } finally { setIsBusy(false); }
  };
  const handleDelete = async (connectionId: string) => {
    setIsBusy(true);
    setConnectionMessage("");
    try {
      const response = await apiClient.deleteRuntimeSettingsConnection(connectionId);
      setActiveConnectionId(response.active_connection_id);
      setSetupComplete(response.connections.length > 0);
      setSelectedConnectionId(response.active_connection_id || "");
      await handleInvalidateRuntime();
    } catch (caught) {
      const detail = caught instanceof Error ? caught.message : String(caught);
      setConnectionMessage(translate("settings.delete_failed", { detail }));
    } finally { setIsBusy(false); }
  };
  const whisperStatusMessage =
    whisperDownloadView.phase === "failed"
      ? translate(whisperDownloadView.errorCode === "storage_error" ? "runtime_setup.whisper_disk_space_error" : "settings.whisper_download_failed")
      : whisperDownloadView.phase === "ready"
        ? translate("settings.whisper_downloaded", { path: displayWhisperCachePath(whisperStatusQuery.data?.cached_path || selectedWhisperModel) })
        : whisperDownload.isBusy
          ? translate("settings.whisper_downloading")
        : whisperStatusQuery.data?.cached
          ? translate("settings.whisper_cached", { path: displayWhisperCachePath(whisperStatusQuery.data.cached_path) })
          : translate("settings.whisper_not_cached");
  const openLicenses = async () => {
    if (licensesOpen) { setLicensesOpen(false); return; }
    setLicensesPage(0);
    setLicensesOpen(true);
    if (licensesText) return;
    setLicensesLoading(true);
    setLicensesError(false);
    try {
      const response = await fetch("/THIRD_PARTY_NOTICES.txt");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setLicensesText(await response.text());
    } catch {
      setLicensesError(true);
    } finally {
      setLicensesLoading(false);
    }
  };
  const licensePageCount = Math.ceil(licensesText.length / LICENSE_PAGE_CHARS);
  const visibleLicenses = licensesText.slice(
    licensesPage * LICENSE_PAGE_CHARS,
    (licensesPage + 1) * LICENSE_PAGE_CHARS,
  );
  const changeLicensesPage = (delta: number) => {
    licensesTextRef.current?.scrollTo(0, 0);
    setLicensesPage(page => page + delta);
  };

  return (
    <div style={{ display: "grid", gap: "1rem", minWidth: 0 }} {...semanticAttributes(SEMANTIC_IDS.settings.screen)}>
      <section style={cardStyle}>
        <h2 style={{ margin: 0, fontSize: "1.75rem", color: "var(--color-text)" }}>{translate("settings.title")}</h2>
        <p style={{ margin: 0, lineHeight: 1.6, color: "var(--color-text-muted)" }}>{translate("settings.body")}</p>
        {!readinessQuery.isPending && !runtimeReady ? <p style={{ margin: 0, color: "var(--color-warning)", lineHeight: 1.6 }}>{translate("settings.needs_setup_info")}</p> : null}
      </section>
      <JournalPanel locale={locale} />
      <SavedConnectionsPanel
        connections={connections}
        locale={locale}
        onDelete={(connectionId) => { void handleDelete(connectionId); }}
        onEdit={openSetup}
        onOpenSetup={() => openSetup("__new__")}
        onSelectConnection={setSelectedConnectionId}
        onSetDefault={(connectionId) => { void handleSetDefault(connectionId); }}
        selectedConnectionId={displayedConnectionId}
      />
      {connectionMessage ? <p role="alert">{connectionMessage}</p> : null}
      {setupNotice ? <p role="status">{setupNotice}</p> : null}
      {connectionNotice ? <p role="status">{connectionNotice}</p> : null}
      {secondary && activeConnection ? <p role="status">{translate(otherAccountNotice(secondary.label, activeConnection.label), {
        connected: secondary.label, active: activeConnection.label,
      })}</p> : null}
      {runtimeSettingsQuery.isError ? <p role="alert">{translate("settings.load_failed")}</p> : null}
      <section style={cardStyle} data-testid="settings-feedback-mode">
        <h2 style={{ margin: 0, fontSize: "1.2rem" }}>{translate("settings.feedback_mode_title")}</h2>
        <p style={{ margin: 0 }}>{translate("settings.feedback_mode_current", {
          mode: preferences.feedbackMode === "chatgpt_handoff"
            ? translate("settings.feedback_mode_handoff")
            : activeConnection || runtimeQuery.data?.configured
              ? translate("settings.feedback_mode_connected", { provider: activeConnection?.provider_label || runtimeQuery.data?.provider || translate("settings.provider") })
              : translate("settings.feedback_mode_unavailable"),
        })}</p>
        <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
          {choice.message && <p role="alert">{translate(choice.message)}</p>}
          {choice.deferred && <p role="status">{translate("tutor_access.tutor_after_take")}</p>}
          <Button aria-pressed={preferences.feedbackMode === "openrouter"} disabled={choice.pending || choice.deferred || !mayUseAccountRoutes(readAgeBand()) ||
            (!activeConnection && !runtimeQuery.data?.configured) || (!LOCAL_TUTOR_ENABLED && isLocalTutorConnection(activeConnection))}
            onClick={() => choice.choose("tutor")} data-testid="settings-use-tutor">
            {translate("settings.feedback_mode_use_tutor")}
          </Button>
        </div>
        {!activeConnection && !runtimeQuery.data?.configured && <p style={{ margin: 0 }}>
          {translate("settings.feedback_mode_no_tutor")}{" "}
          <Button onClick={() => openSetup("__new__")}>{translate("settings.feedback_mode_open_setup")}</Button>
        </p>}
      </section>
      <section style={cardStyle}>
        <h2 style={{ margin: 0, fontSize: "1.2rem", color: "var(--color-text)" }}>
          {translate("settings.appearance")}
        </h2>
        <label style={{ display: "grid", gap: "0.35rem" }}>
          <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
            {translate("settings.appearance")}
          </span>
          <select
            value={preferences.appearance}
            onChange={(event) => setAppearance(event.currentTarget.value as "system" | "light" | "dark")}
            style={inputStyle}
            {...semanticAttributes(SEMANTIC_IDS.settings.appearance)}
          >
            <option value="system">{translate("settings.appearance_system")}</option>
            <option value="light">{translate("settings.appearance_light")}</option>
            <option value="dark">{translate("settings.appearance_dark")}</option>
          </select>
        </label>
        <fieldset className={styles.palettePicker}>
          <legend>{translate("settings.palette")}</legend>
          <div className={styles.palettes}>
            {PALETTES.map(id => (
              <label key={id} className={styles.palette}>
                <span aria-hidden="true" className={styles.swatch} data-palette={id} />
                <input type="radio" name="palette" value={id} checked={preferences.palette === id}
                  onChange={() => setPalette(id)} />
                <span>{translate(`settings.palette_names.${id}`)}</span>
              </label>
            ))}
          </div>
          <Button variant="quiet" onClick={() => setPalette(DEFAULT_PALETTE)}>
            {translate("settings.palette_reset")}
          </Button>
        </fieldset>
      </section>
      <section
        style={cardStyle}
        {...semanticAttributes(SEMANTIC_IDS.settings.sectionRuntimeDefaults)}
      >
        <div style={{ display: "grid", gap: "0.35rem" }}>
          <h2 style={{ margin: 0, fontSize: "1.2rem", color: "var(--color-text)" }}>
            {translate("settings.ui_locale")}
          </h2>
          <p style={{ margin: 0, lineHeight: 1.6, color: "var(--color-text-muted)" }}>
            {translate("settings.body")}
          </p>
        </div>

        <label style={{ display: "grid", gap: "0.35rem" }}>
          <span style={{ fontWeight: 600, color: "var(--color-text-muted)" }}>
            {translate("settings.ui_locale")}
          </span>
          <select
            value={selectedUiLocale}
            onChange={(event) => setSelectedUiLocale(event.target.value as UiLocale)}
            style={inputStyle}
            {...semanticAttributes(SEMANTIC_IDS.settings.uiLocale)}
          >
            {SUPPORTED_UI_LOCALES.map((option) => (
              <option
                key={option}
                value={option}
              >
                {uiLocaleNativeName(option)}
              </option>
            ))}
          </select>
        </label>

        <p style={{ margin: 0 }} {...semanticAttributes(SEMANTIC_IDS.settings.whisperModel)}>
          {translate("settings.whisper_model")}: {LOCAL_WHISPER_MODEL}
        </p>

        <Button disabled={isBusy || !runtimeSettingsQuery.data} onClick={() => void handleSavePreferences()} style={{ width: "fit-content" }} {...semanticAttributes(SEMANTIC_IDS.settings.savePreferences)}>
          {translate("settings.save_preferences")}
        </Button>
        {preferencesMessage ? <p role="status">{preferencesMessage}</p> : null}

        <p
          role={whisperDownloadView.phase === "failed" ? "alert" : undefined}
          style={{
            margin: 0,
            lineHeight: 1.55,
            color:
              whisperDownloadView.phase === "failed"
                ? "var(--color-error)"
                : whisperStatusQuery.data?.cached && !whisperDownload.isBusy
                  ? "var(--color-success)"
                  : "var(--color-warning)",
          }}
        >
          {whisperStatusMessage}
        </p>
        <WhisperDiskSpace status={whisperStatusQuery.data} translate={translate} locale={locale} />
        <WhisperDownloadProgress view={whisperDownloadView} translate={translate} locale={locale} />

        <button
          type="button"
          disabled={isBusy || whisperDownload.isBusy || Boolean(whisperStatusQuery.data?.cached)}
          onClick={() => {
            void whisperDownload.start();
          }}
          style={{ ...actionButtonStyle, width: "fit-content" }}
        >
          {whisperDownloadView.phase === "failed"
            ? translate("runtime_setup.whisper_download_retry")
            : translate("settings.whisper_download")}
        </button>

        <div
          style={{
            display: "grid",
            gap: "0.75rem",
            gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
          }}
        >
          <article style={cardStyle}>
            <strong style={{ color: "var(--color-text-muted)" }}>{translate("settings.provider")}</strong>
            <span style={{ color: "var(--color-text)" }}>{activeConnection?.provider_label || runtimeQuery.data?.provider || "-"}</span>
          </article>
          <article style={cardStyle}>
            <strong style={{ color: "var(--color-text-muted)" }}>{translate("settings.model")}</strong>
            <span style={{ color: "var(--color-text)" }}>{activeConnection?.model || runtimeQuery.data?.model || "-"}</span>
          </article>
          <article style={cardStyle}>
            <strong style={{ color: "var(--color-text-muted)" }}>{translate("settings.base_url")}</strong>
            <span style={{ color: "var(--color-text)", lineHeight: 1.5 }}>
              {activeConnection?.base_url || runtimeQuery.data?.base_url || "-"}
            </span>
          </article>
        </div>
      </section>

      <SupportPanel
        activeConnectionId={runtimeSettingsQuery.data?.active_connection_id || preferences.activeConnectionId}
        locale={locale}
      />

      <section style={cardStyle} aria-labelledby="settings-privacy-heading">
        <h2 id="settings-privacy-heading" style={{ margin: 0, fontSize: "1.2rem" }}>{translate("settings.privacy_title")}</h2>
        <p style={{ margin: 0, lineHeight: 1.6 }}>{translate("settings.privacy_local")}</p>
        <p style={{ margin: 0, lineHeight: 1.6 }}>{translate("settings.privacy_cloud")}</p>
        <p style={{ margin: 0, lineHeight: 1.6 }}>{translate("settings.privacy_audio")}</p>
      </section>

      <section style={cardStyle} aria-labelledby="settings-about-heading">
        <h2 id="settings-about-heading" style={{ margin: 0, fontSize: "1.2rem" }}>{translate("settings.about_title")}</h2>
        <p style={{ margin: 0 }}>{translate("settings.about_version", { version: tauriConfig.version })}</p>
        <p style={{ margin: 0 }}>{translate("settings.about_commit", { commit: import.meta.env.VITE_VOSTAVO_BUILD_COMMIT || "development" })}</p>
        <a href="/THIRD_PARTY_NOTICES.txt" aria-controls="settings-license-text" aria-expanded={licensesOpen}
          onClick={(event) => { event.preventDefault(); void openLicenses(); }}>
          {translate("settings.about_licenses")}
        </a>
        {licensesOpen ? <div id="settings-license-text" className={styles.licenseViewer}>
          {licensesLoading ? <p role="status">{translate("settings.about_licenses_loading")}</p> : null}
          {licensesError ? <p role="alert">{translate("settings.about_licenses_failed")}</p> : null}
          {licensesText ? <>
            <div className={styles.licensePager}>
              <button type="button" disabled={licensesPage === 0} onClick={() => changeLicensesPage(-1)}>{translate("settings.about_licenses_previous")}</button>
              <span role="status">{translate("settings.about_licenses_page", { page: licensesPage + 1, total: licensePageCount })}</span>
              <button type="button" disabled={licensesPage + 1 >= licensePageCount} onClick={() => changeLicensesPage(1)}>{translate("settings.about_licenses_next")}</button>
            </div>
            <pre ref={licensesTextRef} className={styles.licenseText} role="region" tabIndex={0} aria-label={`${translate("settings.about_licenses")}: ${translate("settings.about_licenses_page", { page: licensesPage + 1, total: licensePageCount })}`}>{visibleLicenses}</pre>
          </> : null}
        </div> : null}
      </section>

      <section style={cardStyle}>
        <h2 style={{ margin: 0, fontSize: "1.2rem", color: "var(--color-text)" }}>
          {translate("settings.return_title")}
        </h2>
        <button
          type="button"
          onClick={() => navigate(returnPath)}
          style={{ ...actionButtonStyle, width: "fit-content" }}
          {...semanticAttributes(SEMANTIC_IDS.settings.return)}
        >
          {translate("settings.back")}
        </button>
      </section>
    </div>
  );
};
