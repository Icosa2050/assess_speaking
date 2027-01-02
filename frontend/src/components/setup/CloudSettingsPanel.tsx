import { INTERNAL_V5 } from "@/lib/navigation";
import { CurrentSharingSummary } from "@/lib/setup/sharing";
import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { buildApiUrl, desktopSessionHeaders } from "@/lib/runtime/environment";
import { isDesktopRuntime } from "@/lib/runtime/desktopBridge";
import { confirmLocalDraft } from "@/lib/runtime/confirmLocalDraft";
import { refreshTutor, useAcceptTutorChoice } from "@/lib/setup/useTutorStatus";
import type { RuntimeSettingsConnection, RuntimeSettingsResponse } from "@/lib/api/types";
import type { UiLocale } from "@/lib/state/sessionDraft";
import { createTranslator } from "@/lib/i18n";
import { FREE_TUTOR_MODELS, GATED_FREE_TUTOR_MODEL, HAS_GATED_FREE_TUTOR, HYDROGEN_ESTIMATED_COST_CENTS, HYDROGEN_UPPER_COST_CENTS, HYDROGEN_GLOBAL_BASE_URL, PAID_TUTOR_MODEL } from "@/lib/setup/primaryTutorRoute";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";

import styles from "./CloudSettingsPanel.module.css";

export type CloudSettings = {
  version: number; asr_provider: string; asr_connection_id: string; asr_model: string;
  openrouter_modes: Record<string, string>; fallback_connection_id: string; paid_fallback_enabled: boolean;
  monthly_budget_usd: number; max_output_tokens: number;
};
export type CloudResponse = { settings: CloudSettings; spending:
  { status?: "ok"; month?: string; spent_usd: number; reserved_usd: number; unresolved_requests: string[] } |
  { status: "unreadable" | "unavailable" } };
const accessReasons = new Set(["limit_required", "limit_exhausted", "price_unavailable", "limit_check_failed", "reconnect",
  "manual_account", "paid_model", "free_model", "free_check_failed"]);
export async function cloudRequest<T>(path = "", method = "GET", body?: object): Promise<T> {
  const response = await fetch(buildApiUrl(`/v1/runtime/cloud${path}`), {
    method, headers: {...desktopSessionHeaders(), "X-Vostavo-Client": "desktop", "Content-Type": "application/json"},
    body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(30_000),
  });
  const value = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof value?.detail === "string" ? value.detail : value?.detail?.detail;
    const serverDetail = typeof detail === "string" ? detail.trim() : "";
    throw Object.assign(new Error(serverDetail || "Cloud settings could not be updated."), { responseStatus: response.status, serverDetail, reason: value?.reason });
  }
  return value as T;
}
export function KeySettingsLink({ label }: { label: string }) {
  const [showAddress, setShowAddress] = useState(false);
  const address = "https://openrouter.ai/settings/keys";
  return <a href={address} target="_blank" rel="noopener noreferrer" onClick={event => {
    if (showAddress || !isDesktopRuntime()) return;
    event.preventDefault();
    void cloudRequest("/openrouter/key-settings/open-browser", "POST").catch(() => setShowAddress(true));
  }}>{showAddress ? address : label}</a>;
}

const words: Record<UiLocale, string[]> = {
  en: ["Cloud services", "Transcription", "Local Whisper", "Groq cloud transcription", "Groq account", "Speech model", "OpenRouter access", "Current settings", "Free models only", "Paid, with spending controls", "Allow paid fallback", "Fallback account", "Monthly OpenRouter app budget (USD)", "Save cloud settings", "Saved", "Connect OpenRouter", "Continue in your browser", "Cancel", "Groq is free only on its Free plan. Managed paid OpenRouter requests require a provider key limit. Disconnect removes the local key; revoke it separately in OpenRouter.", "Spent / reserved (USD)", "Select a saved connection", "Choose an OpenRouter model in the connection form after login.", "Verify uncertain spending in the provider dashboard before retrying paid requests.", "Provider-confirmed cost (USD)", "I checked the actual charge in the provider dashboard", "Reconcile spending", "Spending controls apply to OpenRouter connections set to Paid. Current settings retains the connection’s existing billing behavior."],
  it: ["Servizi cloud", "Trascrizione", "Whisper locale", "Trascrizione cloud Groq", "Account Groq", "Modello vocale", "Accesso OpenRouter", "Impostazioni attuali", "Solo modelli gratuiti", "A pagamento, con limiti di spesa", "Consenti alternativa a pagamento", "Account alternativo", "Budget mensile OpenRouter dell’app (USD)", "Salva impostazioni cloud", "Salvato", "Collega OpenRouter", "Continua nel browser", "Annulla", "Groq è gratuito solo con il piano Free. Le richieste OpenRouter con limiti di spesa richiedono un limite sulla chiave. La disconnessione rimuove la chiave locale; revocala anche in OpenRouter.", "Speso / riservato (USD)", "Scegli una connessione salvata", "Dopo l’accesso, scegli un modello OpenRouter nel modulo della connessione.", "Verifica le spese incerte nel pannello del servizio prima di riprovare.", "Costo confermato dal servizio (USD)", "Ho verificato l’addebito effettivo nel pannello del servizio", "Riconcilia spesa", "I limiti di spesa si applicano alle connessioni OpenRouter impostate a pagamento. Impostazioni attuali mantiene il comportamento di fatturazione esistente."],
  de: ["Cloud-Dienste", "Transkription", "Lokales Whisper", "Groq Cloud-Transkription", "Groq-Konto", "Sprachmodell", "OpenRouter-Zugriff", "Aktuelle Einstellungen", "Nur kostenlose Modelle", "Kostenpflichtig mit Ausgabenlimit", "Kostenpflichtige Alternative erlauben", "Alternatives Konto", "Monatliches OpenRouter-App-Budget (USD)", "Cloud-Einstellungen speichern", "Gespeichert", "OpenRouter verbinden", "Im Browser fortfahren", "Abbrechen", "Groq ist nur im Free-Tarif kostenlos. Verwaltete kostenpflichtige OpenRouter-Anfragen benötigen ein Schlüssellimit. Trennen entfernt den lokalen Schlüssel; widerrufe ihn zusätzlich bei OpenRouter.", "Ausgegeben / reserviert (USD)", "Gespeicherte Verbindung wählen", "Nach der Anmeldung ein OpenRouter-Modell im Verbindungsformular wählen.", "Unklare Ausgaben im Anbieter-Dashboard vor dem erneuten Versuch prüfen.", "Beim Anbieter bestätigte Kosten (USD)", "Ich habe die tatsächliche Gebühr im Anbieter-Dashboard geprüft", "Ausgaben abgleichen", "Ausgabenlimits gelten für OpenRouter-Verbindungen mit kostenpflichtigem Zugriff. Aktuelle Einstellungen behält die bestehende Abrechnung bei."],
  es: ["Servicios en la nube", "Transcripción", "Whisper local", "Transcripción Groq en la nube", "Cuenta Groq", "Modelo de voz", "Acceso OpenRouter", "Configuración actual", "Solo modelos gratuitos", "De pago, con límites de gasto", "Permitir alternativa de pago", "Cuenta alternativa", "Presupuesto mensual OpenRouter de la app (USD)", "Guardar configuración", "Guardado", "Conectar OpenRouter", "Continuar en el navegador", "Cancelar", "Groq es gratuito solo con el plan Free. Las solicitudes OpenRouter con límites de gasto requieren un límite en la clave. Desconectar elimina la clave local; revócala también en OpenRouter.", "Gastado / reservado (USD)", "Elegir conexión guardada", "Después de iniciar sesión, elige un modelo OpenRouter en el formulario.", "Verifica los gastos inciertos en el panel del proveedor antes de reintentar.", "Coste confirmado por el proveedor (USD)", "He comprobado el cargo real en el panel del proveedor", "Conciliar gastos", "Los límites de gasto se aplican a conexiones OpenRouter configuradas de pago. Configuración actual conserva la facturación existente."],
  fr: ["Services cloud", "Transcription", "Whisper local", "Transcription cloud Groq", "Compte Groq", "Modèle vocal", "Accès OpenRouter", "Paramètres actuels", "Modèles gratuits uniquement", "Payant, avec limites de dépenses", "Autoriser une alternative payante", "Compte alternatif", "Budget mensuel OpenRouter de l’app (USD)", "Enregistrer les paramètres", "Enregistré", "Connecter OpenRouter", "Continuer dans le navigateur", "Annuler", "Groq est gratuit uniquement avec le forfait Free. Les requêtes OpenRouter payantes gérées exigent une limite sur la clé. Déconnecter supprime la clé locale ; révoquez-la aussi dans OpenRouter.", "Dépensé / réservé (USD)", "Choisir une connexion enregistrée", "Après connexion, choisissez un modèle OpenRouter dans le formulaire.", "Vérifiez les dépenses incertaines dans le tableau de bord du fournisseur avant de réessayer.", "Coût confirmé par le fournisseur (USD)", "J’ai vérifié le montant facturé dans le tableau de bord du fournisseur", "Rapprocher les dépenses", "Les limites de dépenses s’appliquent aux connexions OpenRouter configurées comme payantes. Paramètres actuels conserve la facturation existante."],
};
const recoveryCopy = {
  en: ["Retry loading", "Loading cloud settings…", "This connection is available for this app session only. Reconnect after restarting.", "A selected account is unavailable. Choose a saved account before saving."],
  it: ["Riprova caricamento", "Caricamento impostazioni cloud…", "Questa connessione è disponibile solo in questa sessione. Ricollegala dopo il riavvio.", "Un account selezionato non è disponibile. Scegli un account salvato prima di salvare."],
  de: ["Erneut laden", "Cloud-Einstellungen werden geladen…", "Diese Verbindung ist nur in dieser Sitzung verfügbar. Nach dem Neustart erneut verbinden.", "Ein gewähltes Konto ist nicht verfügbar. Vor dem Speichern ein gespeichertes Konto wählen."],
  es: ["Reintentar carga", "Cargando configuración…", "Esta conexión está disponible solo en esta sesión. Vuelve a conectarla tras reiniciar.", "Una cuenta seleccionada no está disponible. Elige una cuenta guardada antes de guardar."],
  fr: ["Réessayer le chargement", "Chargement des paramètres…", "Cette connexion est disponible uniquement pour cette session. Reconnectez-la après le redémarrage.", "Un compte sélectionné est indisponible. Choisissez un compte enregistré avant de sauvegarder."],
};
const removeAccountLabels: Record<UiLocale, string> = {en:"Remove unavailable accounts", it:"Rimuovi account non disponibili", de:"Nicht verfügbare Konten entfernen", es:"Eliminar cuentas no disponibles", fr:"Retirer les comptes indisponibles"};
export function CloudSettingsPanel({locale, connections, secondaryId, choicePending, choiceDeferred, tutorRevision, onSignedIn, onAccessReady, onAccessSaved, onPracticeOnly, onNextStep, nextStep = "practice"}: {
  secondaryId?: string; choicePending?: boolean; choiceDeferred?: boolean; tutorRevision?: number; onAccessSaved?: (id: string, ready: boolean) => void;
  locale: UiLocale; connections: RuntimeSettingsConnection[];
  onSignedIn?: (id: string, becameActive?: boolean) => void; onAccessReady?: (id: string) => void;
  onPracticeOnly?: () => void; onNextStep?: () => void; nextStep?: "practice" | "review";
}) {
  const t = words[locale]; const recovery = recoveryCopy[locale]; const client = useQueryClient();
  const translate = createTranslator(locale);
  const query = useQuery({queryKey:["runtime","cloud"], queryFn: () => cloudRequest<CloudResponse>(), retry:false});
  const spending = query.data?.spending;
  const totals = spending && "spent_usd" in spending ? spending : undefined;
  const [settings, setSettings] = useState<CloudSettings | null>(null);
  const [message, setMessage] = useState(""); const [working, setBusy] = useState(false);
  const busy = working || choicePending;
  const [restartFailed, setRestartFailed] = useState(false);
  const [accessResult, setAccessResult] = useState<{id:string; ready:boolean} | null>(null);
  const [accessError, setAccessError] = useState<{id: string; reason: string} | null>(null);
  const [costs, setCosts] = useState<Record<string, string>>({});
  const [confirmed, setConfirmed] = useState<Record<string, boolean>>({});
  const [attempt, setAttempt] = useState(""); const [url, setUrl] = useState("");
  const [manualAttempt, setManualAttempt] = useState("");
  const initialized = useRef(false);
  const signedInCallback = useRef(onSignedIn);
  signedInCallback.current = onSignedIn;
  const modeEdits = useRef(new Set<string>());
  const fallbackEdited = useRef(false);
  useEffect(() => {
    if (!query.data) return;
    setSettings(current => {
      if (!initialized.current || !current) {
        initialized.current = true;
        return query.data.settings;
      }
      const modes = { ...query.data.settings.openrouter_modes };
      for (const id of modeEdits.current) {
        if (current.openrouter_modes[id]) modes[id] = current.openrouter_modes[id];
        else delete modes[id];
      }
      return { ...current, openrouter_modes: modes,
        fallback_connection_id: fallbackEdited.current ? current.fallback_connection_id : query.data.settings.fallback_connection_id,
        paid_fallback_enabled: fallbackEdited.current ? current.paid_fallback_enabled : query.data.settings.paid_fallback_enabled };
    });
  }, [query.data]);
  useEffect(() => {
    if (!attempt) return; let stopped=false; let timer: ReturnType<typeof setTimeout>;
      const poll=async()=>{ try {
        const result=await cloudRequest<{status:string;detail?:string;connection_id?:string;became_active?:boolean}>(`/openrouter/attempts/${attempt}`);
      if(stopped)return;
      if(["waiting","processing"].includes(result.status)) {timer=setTimeout(()=>void poll(),1500);return;}
      setAttempt(""); setUrl("");
      const failure = result.status === "expired" || result.status === "cancelled" ? result.status : "failed";
      setMessage(result.status === "connected" ? result.became_active === false ? "" : translate("tutor_access.signed_in")
        : INTERNAL_V5 ? translate("tutor_access.login_" + failure) : result.detail || result.status);
        if (result.status === "connected" && result.connection_id) {
          signedInCallback.current?.(result.connection_id, result.became_active);
        }
      await refreshTutor(client);
    } catch (error) {
      if (stopped) return;
      setMessage(INTERNAL_V5 ? translate("tutor_access.login_failed") : String(error));
      setAttempt("");
      if (INTERNAL_V5) setUrl("");
    }}; void poll();
    return()=>{stopped=true;clearTimeout(timer);};
    },[attempt, client, locale]);
  const act = async (action: () => Promise<void>, failure?: string) => {
    setBusy(true); setMessage(""); setAccessError(null);
    try { await action(); }
    catch (error) { setMessage(failure ?? (error instanceof Error ? error.message : String(error))); }
    finally { setBusy(false); }
  };
  const update = (patch: Partial<CloudSettings>) => setSettings(current => {
    if (!current) return current;
    if ("fallback_connection_id" in patch || "paid_fallback_enabled" in patch) fallbackEdited.current = true;
    if (patch.openrouter_modes) {
      for (const id of new Set([...Object.keys(current.openrouter_modes), ...Object.keys(patch.openrouter_modes)])) {
        if (current.openrouter_modes[id] !== patch.openrouter_modes[id]) modeEdits.current.add(id);
      }
    }
    const next = { ...current, ...patch };
    if (patch.openrouter_modes && current.paid_fallback_enabled && current.fallback_connection_id &&
        patch.openrouter_modes[current.fallback_connection_id] !== "paid") {
      next.paid_fallback_enabled = false;
      fallbackEdited.current = true;
    }
    return next;
  });
  const missingAccount = settings && [settings.asr_provider === "groq" ? settings.asr_connection_id : "", settings.fallback_connection_id, ...Object.keys(settings.openrouter_modes)].filter(Boolean).some(id => !connections.some(c => c.connection_id === id));
  const restingBackup = settings?.paid_fallback_enabled && connections.find(c =>
    c.is_default && c.provider_key === "openrouter" && c.connection_id === settings.fallback_connection_id);
  const validBudget = Boolean(settings && Number.isFinite(settings.monthly_budget_usd) &&
    settings.monthly_budget_usd >= 0.01 && settings.monthly_budget_usd <= 1000);
  const accept = useAcceptTutorChoice(tutorRevision);
  const chooseAccess = (connectionId: string, mode: "paid" | "free", model: string) => void act(async () => {
    if (!settings || !validBudget) return;
    const choiceChanged = async () => {
      await refreshTutor(client);
      setMessage(translate("tutor_access.choice_changed"));
    };
    let result: {ready:boolean} & Pick<RuntimeSettingsResponse, "tutor_revision" | "tutor_intent">;
    try {
      if (tutorRevision === undefined) throw new Error("Missing Tutor revision");
      result = await cloudRequest(`/openrouter/connections/${connectionId}/access`, "POST", {
        mode, model, monthly_budget_usd: settings.monthly_budget_usd, tutor_intent: "tutor", expected_revision: tutorRevision,
      });
    } catch (error) {
      if (error instanceof Error && "responseStatus" in error && error.responseStatus === 409) return choiceChanged();
      if (tutorRevision === undefined) await refreshTutor(client);
      const code = error instanceof Error && "reason" in error ? error.reason : undefined;
      const detail = error instanceof Error && "serverDetail" in error && typeof error.serverDetail === "string" ? error.serverDetail : "";
      if (typeof code === "string" && accessReasons.has(code)) setAccessError({ id: connectionId, reason: code });
      else setMessage(detail || translate("tutor_access.choice_failed"));
      return;
    }
    const refreshing = accept(result, "tutor", { id: connectionId, model });
    modeEdits.current.delete(connectionId);
    if (!refreshing) return choiceChanged();
    await refreshing;
    const latest = client.getQueryData<RuntimeSettingsResponse>(["runtime", "settings"]);
    if (result.tutor_revision !== undefined && (latest?.tutor_revision ?? 0) > result.tutor_revision) return choiceChanged();
    onAccessSaved?.(connectionId, result.ready);
    setSettings(current => current && {...current, openrouter_modes:{...current.openrouter_modes, [connectionId]:mode}});
    setAccessResult({id:connectionId, ready:result.ready});
    if (result.ready) onAccessReady?.(connectionId);
  });
  return <Card as="section" aria-label={t[0]} className={styles.panel}>
    {query.isPending && <p role="status">{recovery[1]}</p>}
    {query.isError && <Button type="button" onClick={()=>void query.refetch()}>{recovery[0]}</Button>}
    {missingAccount && <><p role="status">{recovery[3]}</p><Button type="button" disabled={busy} onClick={()=>setSettings(current=>{
      if(!current)return current;
      const exists=(id:string)=>connections.some(c=>c.connection_id===id);
      const speechAvailable=exists(current.asr_connection_id);
      const fallbackAvailable=exists(current.fallback_connection_id);
      for (const id of Object.keys(current.openrouter_modes)) if (!exists(id)) modeEdits.current.add(id);
      if (!fallbackAvailable) fallbackEdited.current = true;
      return {...current, asr_provider:speechAvailable?current.asr_provider:"local", asr_connection_id:speechAvailable?current.asr_connection_id:"",
        fallback_connection_id:fallbackAvailable?current.fallback_connection_id:"", paid_fallback_enabled:fallbackAvailable&&current.paid_fallback_enabled,
        openrouter_modes:Object.fromEntries(Object.entries(current.openrouter_modes).filter(([id])=>exists(id)))};
    })}>{removeAccountLabels[locale]}</Button></>}
    {connections.some(c=>c.provider_metadata.persistent === false) && <p>{recovery[2]}</p>}
    <h2>{t[0]}</h2><p>{t[18]}</p><p>{t[26]}</p>
    <Button type="button" disabled={busy || Boolean(attempt)} onClick={() => void act(async () => {
      const result = await cloudRequest<{attempt_id: string; authorization_url: string}>("/openrouter/sign-in", "POST");
      setAttempt(result.attempt_id);
      setUrl(result.authorization_url);
      setManualAttempt("");
      try {
        await cloudRequest(`/openrouter/attempts/${result.attempt_id}/open-browser`, "POST");
      } catch (error) {
        if (!INTERNAL_V5) throw error;
        setManualAttempt(result.attempt_id);
      }
    }, INTERNAL_V5 ? translate("tutor_access.login_failed") : undefined)}>{t[15]}</Button>
    {url && attempt && manualAttempt === attempt && <p role="status">{translate("tutor_access.browser_not_open")}</p>}
    {url&&<a href={url} target="_blank" rel="noopener noreferrer">{t[16]}</a>}
    {attempt&&<Button type="button" onClick={()=>void act(async()=>{await cloudRequest("/openrouter/cancel","POST");setAttempt("");setUrl("");})}>{t[17]}</Button>}
      {settings && connections.filter(c => c.provider_key === "openrouter" && c.provider_metadata.auth === "openrouter-pkce" &&
        c.connection_id !== secondaryId && !(choiceDeferred && accessResult?.id === c.connection_id) &&
        (accessResult?.id === c.connection_id || !c.model || !query.data?.settings.openrouter_modes[c.connection_id] || query.data.settings.openrouter_modes[c.connection_id] === "free" &&
          !(FREE_TUTOR_MODELS.gate_passed as string[]).includes(c.model))).map(c =>
        <section key={c.connection_id} aria-label={translate("tutor_access.access_title", {label:c.label})}>
          <h3>{translate("tutor_access.access_title", {label:c.label})}</h3>
          {accessResult?.id === c.connection_id ? <>
            <p role="status">{translate(accessResult.ready ? "tutor_access.ready" : "tutor_access.not_ready")}</p>
            {accessResult.ready && onNextStep ? <Button type="button" variant="primary" onClick={onNextStep}>
              {translate(nextStep === "review" ? "tutor_access.return_review" : "tutor_access.start_practising")}</Button> : null}
          </> : <>
            <p>{translate(c.model && query.data?.settings.openrouter_modes[c.connection_id] === "free" ? "tutor_access.free_unavailable" :
              !c.model && query.data?.settings.openrouter_modes[c.connection_id] ? "tutor_access.missing_model" : "tutor_access.missing_choice")}</p>
            <p>{translate("tutor_access.paid_explain", {budget:settings.monthly_budget_usd.toFixed(2)})}</p>
            {!validBudget && <p role="alert">{translate("tutor_access.invalid_budget")}</p>}
            {c.base_url === HYDROGEN_GLOBAL_BASE_URL ? <p>{translate("tutor_access.estimated_price", {cents:HYDROGEN_ESTIMATED_COST_CENTS, maximum:HYDROGEN_UPPER_COST_CENTS})}</p> : null}
            <Button type="button" disabled={busy || !c.has_api_key || !validBudget} onClick={() => chooseAccess(c.connection_id, "paid", PAID_TUTOR_MODEL)}>
              {translate("tutor_access.use_paid")}</Button>
            {accessError?.id === c.connection_id && <div role="status">
              <p>{translate("tutor_access.access_" + accessError.reason)}</p>
              {(accessError.reason === "limit_required" || accessError.reason === "limit_exhausted") &&
                <KeySettingsLink label={translate("primary_setup.open_key_settings")} />}
            </div>}
            {HAS_GATED_FREE_TUTOR ? <><p>{translate("tutor_access.free_explain", {model:GATED_FREE_TUTOR_MODEL})}</p>
              <Button type="button" disabled={busy || !c.has_api_key || !validBudget} onClick={() => chooseAccess(c.connection_id, "free", GATED_FREE_TUTOR_MODEL)}>
                {translate("tutor_access.use_free")}</Button></> : settings.openrouter_modes[c.connection_id] === "free" ? null : <p>{translate("tutor_access.free_unavailable")}</p>}
          </>}
        </section>)}
    {settings&&<fieldset disabled={busy} style={{display:"grid",gap:".8rem",border:0,padding:0}}>
      <label>{t[1]} <select value={settings.asr_provider} onChange={e=>update({asr_provider:e.target.value})}><option value="local">{t[2]}</option><option value="groq">{t[3]}</option></select></label>
      {settings.asr_provider==="groq"&&<><label>{t[4]} <select value={settings.asr_connection_id} onChange={e=>update({asr_connection_id:e.target.value})}><option value="">{t[20]}</option>{connections.filter(c=>c.provider_key==="groq").map(c=><option key={c.connection_id} value={c.connection_id}>{c.label}</option>)}</select></label><label>{t[5]} <select value={settings.asr_model} onChange={e=>update({asr_model:e.target.value})}><option>whisper-large-v3</option><option>whisper-large-v3-turbo</option></select></label></>}
      {connections.filter(c=>c.provider_key==="openrouter").map(c=><label key={c.connection_id}>{t[6]}: {c.label} <select value={settings.openrouter_modes[c.connection_id]||""} onChange={e=>{const modes={...settings.openrouter_modes};if(e.target.value)modes[c.connection_id]=e.target.value;else delete modes[c.connection_id];setAccessResult(current=>current?.id===c.connection_id?null:current);update({openrouter_modes:modes});}}><option value="">{t[7]}</option><option value="free" disabled={c.provider_metadata.auth === "openrouter-pkce" && !HAS_GATED_FREE_TUTOR}>{t[8]}</option><option value="paid">{t[9]}</option></select></label>)}
      <label>{t[12]} <input type="number" min="0.01" max="1000" step="0.01" value={settings.monthly_budget_usd} onChange={e=>update({monthly_budget_usd:Number(e.target.value)})}/></label>
      <label>{t[11]} <select value={settings.fallback_connection_id} onChange={e=>update({fallback_connection_id:e.target.value,paid_fallback_enabled:false})}>
        <option value="">{t[20]}</option>
        {connections.filter(c => c.provider_key === "openrouter" &&
          (!c.is_default || c.connection_id === settings.fallback_connection_id)).map(c =>
          <option key={c.connection_id} value={c.connection_id}>{c.label} — {c.model}</option>)}
      </select></label>
      {restingBackup && <p role="status">{translate("tutor_access.resting_backup", { label: restingBackup.label })}</p>}
      <label><input type="checkbox" checked={settings.paid_fallback_enabled} disabled={!settings.fallback_connection_id} onChange={e=>update({paid_fallback_enabled:e.target.checked,openrouter_modes:e.target.checked?{...settings.openrouter_modes,[settings.fallback_connection_id]:"paid"}:settings.openrouter_modes})}/>{t[10]}</label>
      <Button variant="primary" type="button" onClick={()=>void act(async()=>{
        const latest = await cloudRequest<CloudResponse>();
        const modes = { ...latest.settings.openrouter_modes };
        for (const id of modeEdits.current) {
          if (settings.openrouter_modes[id]) modes[id] = settings.openrouter_modes[id];
          else delete modes[id];
        }
        const proposed = { ...settings, openrouter_modes: modes,
          fallback_connection_id: fallbackEdited.current ? settings.fallback_connection_id : latest.settings.fallback_connection_id,
          paid_fallback_enabled: fallbackEdited.current ? settings.paid_fallback_enabled : latest.settings.paid_fallback_enabled };
          if (connections.some(c => c.is_default && c.provider_key === "openrouter" && c.provider_metadata.auth === "openrouter-pkce" && c.has_api_key &&
              (!proposed.openrouter_modes[c.connection_id] || !c.model))) throw new Error(translate("tutor_access.save_missing"));
        setSettings(proposed);
        const saved = await cloudRequest<CloudResponse>("", "PUT", proposed);
        modeEdits.current.clear();
        fallbackEdited.current = false;
        setSettings(saved.settings);
        await refreshTutor(client);
        setMessage(t[14]);
      })}>{t[13]}</Button>
    </fieldset>}
    {totals && <p>{t[19]}: {totals.spent_usd.toFixed(2)} / {totals.reserved_usd.toFixed(2)}</p>}
    {spending && !totals && <>
      <p role="alert">{translate("tutor_access.spending_unavailable")}</p>
      {onPracticeOnly && <Button type="button" disabled={busy} onClick={onPracticeOnly}>{translate("tutor_access.practice_only")}</Button>}
      {spending.status === "unreadable" && !restartFailed ? <Button type="button" disabled={busy} onClick={async event => {
        const accept = translate("tutor_access.restart_spending");
        if (!await confirmLocalDraft(translate("tutor_access.restart_spending_confirm"), event.currentTarget,
          { cancel: translate("common.cancel"), accept })) return;
        await act(async () => {
          try {
            await cloudRequest("/spending/restart", "POST", { confirmed: true });
          } catch {
            setRestartFailed(true);
          }
          await refreshTutor(client);
        });
      }}>{translate("tutor_access.restart_spending")}</Button> : <Button type="button" disabled={busy} onClick={() => void act(async () => {
        await refreshTutor(client);
        setRestartFailed(false);
      })}>{recovery[0]}</Button>}
      {restartFailed && <p role="status">{translate("tutor_access.restart_spending_failed")}</p>}
    </>}
    {Boolean(totals?.unresolved_requests.length)&&<p>{t[22]}</p>}
    {totals?.unresolved_requests.map(id => <fieldset key={id} disabled={busy}>
      <legend>{id.slice(0, 8)}</legend>
      <label>{t[23]} <input type="number" min="0" step="0.000001" value={costs[id] ?? ""} onChange={e => setCosts(current => ({...current, [id]: e.target.value}))}/></label>
      <label><input type="checkbox" checked={confirmed[id] ?? false} onChange={e => setConfirmed(current => ({...current, [id]: e.target.checked}))}/>{t[24]}</label>
      <Button type="button" disabled={!confirmed[id] || costs[id] === undefined || costs[id] === "" || !Number.isFinite(Number(costs[id])) || Number(costs[id]) < 0}
        onClick={() => void act(async () => {
          await cloudRequest(`/spending/${id}/reconcile`, "POST", {actual_cost_usd: Number(costs[id]), provider_cost_confirmed: true});
          await refreshTutor(client);
          setMessage(t[14]);
        })}>{t[25]}</Button>
    </fieldset>)}
    {(message||query.isError)&&<p role="status">{message||String(query.error)}</p>}
  <CurrentSharingSummary locale={locale} />
    </Card>;
}
