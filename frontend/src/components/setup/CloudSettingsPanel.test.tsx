import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { CloudSettingsPanel, type CloudSettings } from "./CloudSettingsPanel";
import { renderWithProviders } from "@/test/renderWithProviders";
import type { RuntimeSettingsConnection } from "@/lib/api/types";
import { LocalDraftConfirmation } from "@/components/ui/LocalDraftConfirmation";
import { useReadiness } from "@/lib/setup/useReadiness";
import { queryKeys } from "@/lib/query/queryClient";
import { createTranslator } from "@/lib/i18n";

const settings: CloudSettings = {version:1, asr_provider:"local",asr_connection_id:"",asr_model:"whisper-large-v3",openrouter_modes:{},fallback_connection_id:"",paid_fallback_enabled:false,monthly_budget_usd:5,max_output_tokens:4096};
const record=(id:string, provider:string):RuntimeSettingsConnection=>({connection_id:id,provider_key:provider,provider_choice:provider,provider_label:provider,label:id,model:"vendor/model:free",base_url:"",is_default:false,is_local:false,requires_api_key:true,has_api_key:true,secret_state:"present",last_test_status:"",last_tested_at:"",openrouter_http_referer:"",openrouter_app_title:"",provider_metadata:{}});
afterEach(()=>{cleanup();vi.unstubAllGlobals();});
for (const locale of ["en", "it"] as const) {
  it.each(["limit_required", "limit_exhausted", "limit_check_failed", "reconnect", "manual_account",
    "price_unavailable", "paid_model", "free_model", "free_check_failed"])("localizes access refusal %s (" + locale + ")", async reason => {
    const t = createTranslator(locale);
    const account = { ...record("signed-in", "openrouter"), model: "", is_default: true, provider_metadata: { auth: "openrouter-pkce" } };
    const accepted = vi.fn();
    vi.stubGlobal("fetch", vi.fn(async (url: string) => url.endsWith("/access")
      ? Response.json({ reason, detail: "Server fallback" }, { status: reason.endsWith("_failed") ? 503 : 400 })
      : Response.json({ settings })));
    renderWithProviders(<CloudSettingsPanel locale={locale} connections={[account]} tutorRevision={7} onAccessSaved={accepted} />);
    fireEvent.click(await screen.findByText(t("tutor_access.use_paid")));
    expect(await screen.findByText(t("tutor_access.access_" + reason))).toBeVisible();
    const link = screen.queryByRole("link", { name: t("primary_setup.open_key_settings") });
    if (reason === "limit_required" || reason === "limit_exhausted") {
      expect(link).toHaveAttribute("href", "https://openrouter.ai/settings/keys");
    } else {
      expect(link).toBeNull();
    }
    expect(screen.queryByText("Server fallback")).toBeNull();
    expect(accepted).not.toHaveBeenCalled();
  });
}

it("shows the key settings address when the desktop browser cannot open", async () => {
  const t = createTranslator("en");
  const account = { ...record("signed-in", "openrouter"), model: "", is_default: true, provider_metadata: { auth: "openrouter-pkce" } };
  vi.stubGlobal("__TAURI_INTERNALS__", {});
  const fetcher = vi.fn(async (url: string, _init?: RequestInit) => {
    if (url.endsWith("/access")) return Response.json({ reason: "limit_required" }, { status: 400 });
    if (url.endsWith("/open-browser")) return Response.json({}, { status: 400 });
    return Response.json({ settings });
  });
  vi.stubGlobal("fetch", fetcher);
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[account]} tutorRevision={7} />);
  fireEvent.click(await screen.findByText(t("tutor_access.use_paid")));
  fireEvent.click(await screen.findByRole("link", { name: t("primary_setup.open_key_settings") }));
  const address = "https://openrouter.ai/settings/keys";
  expect(await screen.findByRole("link", { name: address })).toHaveAttribute("href", address);
  expect(fetcher).toHaveBeenCalledWith(expect.stringMatching(/openrouter\/key-settings\/open-browser$/),
    expect.objectContaining({ method: "POST", headers: expect.objectContaining({ "X-Vostavo-Client": "desktop" }) }));
});

it.each([
  [400, "Set a spending limit on this account key before using paid Tutor feedback."],
  [400, "This key's spending limit is used up. Raise its limit or wait for its reset, then check again."],
  [503, "Could not check the spending limit. Try again."],
  [0, ""],
] as const)("shows the access reason or a safe network message (%s %s)", async (status, detail) => {
  const account = { ...record("signed-in", "openrouter"), model: "", is_default: true, provider_metadata: { auth: "openrouter-pkce" } };
  const ready = vi.fn();
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (!url.endsWith("/access")) return Response.json({ settings });
    if (!status) throw new TypeError("Failed to fetch");
    return Response.json({ detail: status === 503 ? { detail } : detail }, { status });
  }));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[account]} tutorRevision={7} onAccessReady={ready} />);
  fireEvent.click(await screen.findByText("Use paid Tutor feedback"));
  expect(await screen.findByText(detail || createTranslator("en")("tutor_access.choice_failed"))).toBeVisible();
  expect(ready).not.toHaveBeenCalled();
});

it.each(["en", "it"] as const)("keeps the active account and budget until a current choice succeeds (%s)", async locale => {
  const t = createTranslator(locale);
  const accounts = [{ ...record("Personal", "openrouter"), is_default: true },
    { ...record("School", "openrouter"), model: "", is_default:false, provider_metadata: {auth:"openrouter-pkce"} }];
  const requests: unknown[] = [];
  const signedIn = vi.fn();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/sign-in")) return Response.json({attempt_id:"login", authorization_url:"https://openrouter.ai/auth"});
    if (url.endsWith("/attempts/login")) return Response.json({status:"connected", connection_id:"School", became_active:false});
    if (url.endsWith("/access")) {
      requests.push(JSON.parse(String(init?.body)));
      return requests.length === 1 ? Response.json({}, {status:409}) : Response.json({ready:true});
    }
    return Response.json({settings});
  }));
  const ready = vi.fn();
  const panel = (revision: number) => <CloudSettingsPanel connections={accounts} locale={locale} tutorRevision={revision} onSignedIn={signedIn} onAccessReady={ready} />;
  const view = renderWithProviders(panel(7));
  fireEvent.click(await screen.findByText(locale === "en" ? "Connect OpenRouter" : "Collega OpenRouter"));
  await waitFor(() => expect(signedIn).toHaveBeenCalledWith("School", false));
  await screen.findByText(t("tutor_access.use_paid"));
  expect(requests).toEqual([]);
  fireEvent.change(screen.getByRole("spinbutton"), {target:{value:"3"}});
  fireEvent.click(screen.getByText(t("tutor_access.use_paid")));
  await screen.findByText(t("tutor_access.choice_changed"));
  view.rerender(panel(8));
  expect(ready).not.toHaveBeenCalled();
  expect(requests).toHaveLength(1);
  expect(screen.getByRole("spinbutton")).toHaveValue(3);
  fireEvent.click(screen.getByText(t("tutor_access.use_paid")));
  await waitFor(() => expect(ready).toHaveBeenCalledWith("School"));
  expect(requests[1]).toMatchObject({expected_revision:8, tutor_intent:"tutor", monthly_budget_usd:3});
});
for (const [locale, paidLabel, savedLabel] of [
  ["en", "Use paid Tutor feedback", "Choose Tutor access for the active connection before saving."],
  ["it", "Usa il feedback del Tutor a pagamento", "Scegli l’accesso al Tutor per la connessione attiva prima di salvare."],
] as const) it(`finishes a signed-in ${locale} connection only after an explicit access press`, async () => {
  const signedIn = { ...record("signed-in", "openrouter"), model: "", base_url: "https://openrouter.ai/api/v1", is_default: true,
    provider_metadata: { auth: "openrouter-pkce" } };
  const ready = vi.fn();
  const next = vi.fn();
  const requests: object[] = [];
  let latest = settings;
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).endsWith("/access")) {
      requests.push(JSON.parse(String(init?.body)));
      latest = { ...latest, openrouter_modes: { "signed-in": "paid" } };
      return new Response(JSON.stringify({ ready: true, reason: "available" }));
    }
    return new Response(JSON.stringify({ settings: latest, spending: {spent_usd:0,reserved_usd:0,unresolved_requests:[]} }));
  }));
  renderWithProviders(<CloudSettingsPanel locale={locale} connections={[signedIn]} tutorRevision={7} onAccessReady={ready} onNextStep={next} />);
  expect(await screen.findByText(/Gemini 4 Hydrogen/)).toBeVisible();
  expect(screen.getByText(locale === "en" ? /4–8 US cents.*21 US cents/ : /4–8 centesimi di dollaro.*21 centesimi di dollaro/)).toBeVisible();
  expect(screen.queryByRole("button", {name:/free Tutor feedback|feedback gratuito del Tutor/})).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", {name:locale === "en" ? "Save cloud settings" : "Salva impostazioni cloud"}));
  expect(await screen.findByText(savedLabel)).toBeVisible();
  expect(requests).toHaveLength(0);
  fireEvent.change(screen.getByRole("spinbutton"), {target:{value:"1"}});
  expect(screen.getByText(/1\.00 USD/)).toBeVisible();
  fireEvent.change(screen.getByRole("spinbutton"), {target:{value:"0"}});
  expect(screen.getByRole("alert")).toHaveTextContent(locale === "en" ? "Enter a monthly limit between 0.01 and 1000 USD." : "Inserisci un limite mensile tra 0,01 e 1000 USD.");
  expect(screen.getByRole("button", {name:paidLabel})).toBeDisabled();
  fireEvent.change(screen.getByRole("spinbutton"), {target:{value:"1"}});
  fireEvent.click(screen.getByRole("button", {name:paidLabel}));
  await waitFor(() => expect(requests).toEqual([{expected_revision:7, tutor_intent:"tutor", mode:"paid", model:"google/gemini-4-hydrogen", monthly_budget_usd:1}]));
  await waitFor(() => expect(ready).toHaveBeenCalledWith("signed-in"));
  await waitFor(() => expect(screen.queryByRole("button", {name:paidLabel})).not.toBeInTheDocument());
  const accessCard = screen.getByRole("region", { name: locale === "en" ? "Finish Tutor setup for signed-in" : "Completa la configurazione del Tutor per signed-in" });
  expect(within(accessCard).getByRole("status")).toHaveTextContent(locale === "en" ? "Tutor feedback is ready." : "Il feedback del Tutor è pronto.");
  fireEvent.click(within(accessCard).getByRole("button", {name:locale === "en" ? "Start practising" : "Inizia a esercitarti"}));
  expect(next).toHaveBeenCalledOnce();
  const mode = screen.getByRole("combobox", {name:locale === "en" ? "OpenRouter access: signed-in" : "Accesso OpenRouter: signed-in"});
  await waitFor(() => expect(mode).toHaveValue("paid"));
  fireEvent.change(mode, {target:{value:""}});
  expect(within(accessCard).queryByText(locale === "en" ? "Tutor feedback is ready." : "Il feedback del Tutor è pronto.")).not.toBeInTheDocument();
  expect(within(accessCard).getByRole("button", {name:paidLabel})).toBeVisible();
});
for (const locale of ["en", "it"] as const) it("offers a return to the same review beside the ready result " + locale, async () => {
  const t = createTranslator(locale);
  const signedIn = { ...record("review", "openrouter"), model: "", is_default: true,
    provider_metadata: { auth: "openrouter-pkce" } };
  const next = vi.fn();
  vi.stubGlobal("fetch", vi.fn(async (url: string) => new Response(JSON.stringify(
    String(url).endsWith("/access") ? { ready: true, reason: "available" }
      : { settings, spending: {spent_usd:0,reserved_usd:0,unresolved_requests:[]} }
  ))));
  renderWithProviders(<CloudSettingsPanel locale={locale} connections={[signedIn]} tutorRevision={7} nextStep="review" onNextStep={next} />);
  fireEvent.click(await screen.findByRole("button", { name: t("tutor_access.use_paid") }));
  const card = await screen.findByRole("region", { name: t("tutor_access.access_title", { label: "review" }) });
  await waitFor(() => expect(within(card).getByRole("status")).toHaveTextContent(t("tutor_access.ready")));
  fireEvent.click(within(card).getByRole("button", { name: t("tutor_access.return_review") }));
  expect(next).toHaveBeenCalledOnce();
});
it("explains an older free selection that cannot provide Tutor feedback", async () => {
  const legacy = { ...record("legacy", "openrouter"), is_default: true, provider_metadata: {auth:"openrouter-pkce"} };
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({
    settings: { ...settings, openrouter_modes: { legacy: "free" } },
    spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] },
  }), { status: 200 })));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[legacy]} />);
  expect(await screen.findByText("No free Tutor model has passed the quality check yet.")).toBeVisible();
  expect(screen.getByRole("button", { name: "Use paid Tutor feedback" })).toBeVisible();
});
it("keeps the accepted access mode when a pending dropdown edit is cleared", async () => {
  const signedIn = { ...record("signed-in", "openrouter"), model: "google/gemini-4-hydrogen", is_default:true,
    provider_metadata:{auth:"openrouter-pkce"} };
  let latest = settings;
  const saved: CloudSettings[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url:string, init?:RequestInit) => {
    if (String(url).endsWith("/access")) {
      latest = {...latest, openrouter_modes:{"signed-in":"paid"}};
      return new Response(JSON.stringify({ready:true, reason:"available"}));
    }
    if (init?.method === "PUT") {
      latest = JSON.parse(String(init.body)) as CloudSettings;
      saved.push(latest);
    }
    return new Response(JSON.stringify({settings:latest, spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}}));
  }));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[signedIn]} tutorRevision={7} />);
  const selector = await screen.findByRole("combobox", {name:"OpenRouter access: signed-in"});
  fireEvent.change(selector, {target:{value:"paid"}});
  fireEvent.change(selector, {target:{value:""}});
  fireEvent.click(screen.getByRole("button", {name:"Use paid Tutor feedback"}));
  await waitFor(() => expect(selector).toHaveValue("paid"));
  fireEvent.click(screen.getByRole("button", {name:"Save cloud settings"}));
  await waitFor(() => expect(saved).toHaveLength(1));
  expect(saved[0].openrouter_modes["signed-in"]).toBe("paid");
  expect(screen.queryByText("Choose Tutor access for the active connection before saving.")).not.toBeInTheDocument();
});
for (const initialMode of ["missing", "paid"] as const) it(`keeps access repair visible with an empty model and ${initialMode} mode`, async () => {
  const signedIn = { ...record("signed-in", "openrouter"), model: "", is_default: true,
    provider_metadata: {auth:"openrouter-pkce"} };
  const initial = {...settings, openrouter_modes: initialMode === "paid" ? {"signed-in":"paid"} : {}};
  const accessRequests: object[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).endsWith("/access")) {
      accessRequests.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify({ready:true, reason:"available"}));
    }
    return new Response(JSON.stringify({settings:initial, spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}}));
  }));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[signedIn]} tutorRevision={7} />);
  const mode = await screen.findByRole("combobox", {name:"OpenRouter access: signed-in"});
  if (initialMode === "missing") fireEvent.change(mode, {target:{value:"paid"}});
  expect(mode).toHaveValue("paid");
  expect(screen.getByRole("region", {name:"Finish Tutor setup for signed-in"})).toBeVisible();
  fireEvent.click(screen.getByRole("button", {name:"Save cloud settings"}));
  expect(await screen.findByText("Choose Tutor access for the active connection before saving.")).toBeVisible();
  expect(screen.getByRole("button", {name:"Use paid Tutor feedback"})).toBeVisible();
  fireEvent.click(screen.getByRole("button", {name:"Use paid Tutor feedback"}));
  await waitFor(() => expect(accessRequests).toEqual([{expected_revision:7, tutor_intent:"tutor", mode:"paid", model:"google/gemini-4-hydrogen", monthly_budget_usd:5}]));
});
for (const auth of ["signed-in", "typed-key"] as const) {
  for (const mode of ["none", "free", "paid"] as const) {
    for (const [modelState, model] of [["none", ""], ["approved", "google/gemini-4-hydrogen"],
      ["other saved", "vendor/older-model"]] as const) {
      it(`shows the correct access path for ${auth}, ${mode} mode, ${modelState} model`, async () => {
        const connection = {...record("matrix", "openrouter"), model, is_default:true,
          provider_metadata: auth === "signed-in" ? {auth:"openrouter-pkce"} : {}};
        const saved = {...settings, openrouter_modes: mode === "none" ? {} : {matrix:mode}};
        vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({settings:saved,
          spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}}))));
        renderWithProviders(<CloudSettingsPanel locale="en" connections={[connection]} />);
        const selector = await screen.findByRole("combobox", {name:"OpenRouter access: matrix"});
        expect(selector).toHaveValue(mode === "none" ? "" : mode);
        const repair = screen.queryByRole("region", {name:"Finish Tutor setup for matrix"});
        if (auth === "signed-in" && (mode !== "paid" || !model)) {
          expect(repair).toBeVisible();
          expect(within(repair!).getByRole("button", {name:"Use paid Tutor feedback"})).toBeEnabled();
        } else {
          expect(repair).not.toBeInTheDocument();
          if (auth === "typed-key") expect(screen.queryByText(/You are signed in/)).not.toBeInTheDocument();
        }
      });
    }
  }
}
it.each(["en", "it"] as const)("keeps a working typed-key connection and its model without a sign-in choice %s", async locale => {
  const t = createTranslator(locale);
  const save = locale === "it" ? "Salva impostazioni cloud" : "Save cloud settings";
  const manual = { ...record("manual", "openrouter"), model: "vendor/previously-saved-model", is_default: true };
  const saved: CloudSettings[] = [];
  vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
    if (init?.method === "PUT") saved.push(JSON.parse(String(init.body)) as CloudSettings);
    return new Response(JSON.stringify({ settings, spending: {spent_usd:0,reserved_usd:0,unresolved_requests:[]} }));
  }));
  renderWithProviders(<CloudSettingsPanel locale={locale} connections={[manual]} />);
  await screen.findByRole("button", { name: save });
  expect(screen.queryByText(t("tutor_access.missing_choice"))).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: t("tutor_access.use_paid") })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: save }));
  await waitFor(() => expect(saved).toHaveLength(1));
  expect(saved[0].openrouter_modes).toEqual({});
});
it("keeps free-only access selectable for a typed-key free model", async () => {
  const manual = { ...record("manual", "openrouter"), is_default: true };
  const saved: CloudSettings[] = [];
  vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
    if (init?.method === "PUT") saved.push(JSON.parse(String(init.body)) as CloudSettings);
    return new Response(JSON.stringify({ settings, spending: {spent_usd:0,reserved_usd:0,unresolved_requests:[]} }));
  }));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[manual]} />);
  const mode = await screen.findByRole("combobox", { name: "OpenRouter access: manual" });
  expect(within(mode).getByRole("option", {name:"Free models only"})).toBeEnabled();
  fireEvent.change(mode, {target:{value:"free"}});
  fireEvent.click(screen.getByRole("button", {name:"Save cloud settings"}));
  await waitFor(() => expect(saved[0].openrouter_modes).toEqual({manual:"free"}));
});
for(const locale of ["en","it"] as const) it(`saves independent cloud ASR and explicit paid fallback (${locale})`,async()=>{
  const saved: CloudSettings[]=[];
  vi.stubGlobal("fetch",vi.fn(async (_url:string,init?:RequestInit)=>{
    if(init?.method==="PUT")saved.push(JSON.parse(String(init.body)));
    return new Response(JSON.stringify({settings,spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}}),{status:200});
  }));
  const { queryClient } = renderWithProviders(<CloudSettingsPanel locale={locale} connections={[record("groq-account","groq"),record("paid-account","openrouter")]}/>);
  queryClient.setQueryData(queryKeys.readiness, { ready: false, checks: [] });
  const panel=screen.getByRole("region",{name:locale==="en"?"Cloud services":"Servizi cloud"});
  await waitFor(()=>expect(within(panel).getAllByRole("combobox")).toHaveLength(3));
  const [asr,mode,fallback]=within(panel).getAllByRole("combobox");
  expect(within(panel).getByRole("checkbox")).not.toBeChecked();
  fireEvent.change(asr,{target:{value:"groq"}});
  fireEvent.change(within(panel).getByLabelText(locale==="en"?"Groq account":"Account Groq"),{target:{value:"groq-account"}});
  fireEvent.change(mode,{target:{value:"free"}});
  fireEvent.change(fallback,{target:{value:"paid-account"}});
  fireEvent.click(within(panel).getByRole("checkbox"));
  fireEvent.click(within(panel).getByRole("button",{name:locale==="en"?"Save cloud settings":"Salva impostazioni cloud"}));
  await waitFor(()=>expect(saved).toHaveLength(1));
  expect(saved[0]).toMatchObject({asr_provider:"groq",asr_connection_id:"groq-account",paid_fallback_enabled:true,fallback_connection_id:"paid-account",openrouter_modes:{"paid-account":"paid"}});
  await waitFor(() => expect(queryClient.getQueryState(queryKeys.readiness)?.isInvalidated).toBe(true));
  expect(String(JSON.stringify(saved))).not.toMatch(/api_key|access_token/);
});

it("keeps newly enabled paid modes when an already mounted form saves other settings", async () => {
  let server = { ...settings, openrouter_modes: {} as Record<string, string> };
  const saved: CloudSettings[] = [];
  vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
    if (init?.method === "PUT") {
      server = JSON.parse(String(init.body)) as CloudSettings;
      saved.push(server);
    }
    return new Response(JSON.stringify({ settings: server,
      spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } }), { status: 200 });
  }));
  const { queryClient } = renderWithProviders(<CloudSettingsPanel locale="en"
    connections={[record("primary", "openrouter"), record("second", "openrouter")]} />);
  const panel = screen.getByRole("region", { name: "Cloud services" });
  await waitFor(() => expect(within(panel).getAllByRole("combobox")).toHaveLength(4));
  const budget = within(panel).getByLabelText("Monthly OpenRouter app budget (USD)");
  fireEvent.change(budget, { target: { value: "7" } });
  server = { ...server, openrouter_modes: { primary: "paid" } };
  await act(async () => { await queryClient.invalidateQueries({ queryKey: ["runtime", "cloud"] }); });
  await waitFor(() => expect(within(panel).getAllByRole("combobox")[1]).toHaveValue("paid"));
  expect(budget).toHaveValue(7);

  // A second primary-flow update can arrive between refetch and Save.
  server = { ...server, openrouter_modes: { primary: "paid", second: "paid" } };
  fireEvent.click(within(panel).getByRole("button", { name: "Save cloud settings" }));
  await waitFor(() => expect(saved).toHaveLength(1));
  expect(saved[0]).toMatchObject({ monthly_budget_usd: 7,
    openrouter_modes: { primary: "paid", second: "paid" } });

  fireEvent.change(within(panel).getAllByRole("combobox")[1], { target: { value: "free" } });
  fireEvent.click(within(panel).getByRole("button", { name: "Save cloud settings" }));
  await waitFor(() => expect(saved).toHaveLength(2));
  expect(saved[1].openrouter_modes).toEqual({ primary: "free", second: "paid" });
});

it("exposes a newly imported missing account so it can be removed after a rejected save", async () => {
  let server = { ...settings, openrouter_modes: {} as Record<string, string> };
  const saved: CloudSettings[] = [];
  vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
    if (init?.method === "PUT") {
      const body = JSON.parse(String(init.body)) as CloudSettings;
      saved.push(body);
      if (body.openrouter_modes.deleted) return new Response(JSON.stringify({ detail: "Choose a saved OpenRouter connection." }), { status: 400 });
      server = body;
    }
    return new Response(JSON.stringify({ settings: server,
      spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } }), { status: 200 });
  }));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[record("primary", "openrouter")]} />);
  const budget = await screen.findByLabelText("Monthly OpenRouter app budget (USD)");
  fireEvent.change(budget, { target: { value: "7" } });
  server = { ...server, openrouter_modes: { deleted: "paid" } };
  fireEvent.click(screen.getByRole("button", { name: "Save cloud settings" }));
  await screen.findByText("Choose a saved OpenRouter connection.");
  fireEvent.click(screen.getByRole("button", { name: "Remove unavailable accounts" }));
  await waitFor(() => expect(screen.queryByRole("button", { name: "Remove unavailable accounts" })).not.toBeInTheDocument());
  fireEvent.click(screen.getByRole("button", { name: "Save cloud settings" }));
  await waitFor(() => expect(saved).toHaveLength(2));
  expect(saved[1].openrouter_modes).toEqual({});
  expect(saved[1].monthly_budget_usd).toBe(7);
});

it("keeps a budget-only save consistent with a newer fallback policy", async () => {
  let server: CloudSettings = { ...settings, fallback_connection_id: "backup", paid_fallback_enabled: true,
    openrouter_modes: { backup: "paid" } };
  const saved: CloudSettings[] = [];
  vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
    if (init?.method === "PUT") {
      server = JSON.parse(String(init.body)) as CloudSettings;
      saved.push(server);
    }
    return new Response(JSON.stringify({ settings: server,
      spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } }), { status: 200 });
  }));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[record("backup", "openrouter")]} />);
  const budget = await screen.findByLabelText("Monthly OpenRouter app budget (USD)");
  expect(screen.getByRole("checkbox")).toBeChecked();
  fireEvent.change(budget, { target: { value: "7" } });
  server = { ...server, paid_fallback_enabled: false, openrouter_modes: { backup: "free" } };
  fireEvent.click(screen.getByRole("button", { name: "Save cloud settings" }));
  await waitFor(() => expect(saved).toHaveLength(1));
  expect(saved[0]).toMatchObject({ monthly_budget_usd: 7, paid_fallback_enabled: false,
    fallback_connection_id: "backup", openrouter_modes: { backup: "free" } });
});

it("retries a failed initial load", async()=>{
  let fail=true;
  vi.stubGlobal("fetch",vi.fn(async()=>new Response(JSON.stringify(fail?{detail:"fixture load failure"}:{settings,spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}}),{status:fail?503:200})));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[]}/>);
  await screen.findByRole("button",{name:"Retry loading"});
  fail=false;
  fireEvent.click(screen.getByRole("button",{name:"Retry loading"}));
  await screen.findByRole("button",{name:"Save cloud settings"});
});

it("keeps the draft and unresolved charge after unsuccessful saves and reconciliation",async()=>{
  vi.stubGlobal("fetch",vi.fn(async(_url:string,init?:RequestInit)=>new Response(JSON.stringify(init?.method && init.method!=="GET"?{detail:"fixture failure"}:{settings,spending:{spent_usd:0,reserved_usd:.2,unresolved_requests:["pending-fixture"]}}),{status:init?.method && init.method!=="GET"?400:200})));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[]}/>);
  const budget=await screen.findByLabelText("Monthly OpenRouter app budget (USD)");
  fireEvent.change(budget,{target:{value:"7"}});
  fireEvent.click(screen.getByRole("button",{name:"Save cloud settings"}));
  await screen.findByText("fixture failure");
  expect(budget).toHaveValue(7);
  fireEvent.change(screen.getByLabelText("Provider-confirmed cost (USD)"),{target:{value:"0.1"}});
  fireEvent.click(screen.getByLabelText("I checked the actual charge in the provider dashboard"));
  fireEvent.click(screen.getByRole("button",{name:"Reconcile spending"}));
  await waitFor(()=>expect(screen.getByLabelText("Provider-confirmed cost (USD)")).toHaveValue(.1));
  expect(screen.getByText(/0.00 \/ 0.20/)).toBeInTheDocument();
});

for(const status of ["failed","cancelled","expired"]) it(`shows terminal ${status} and allows reconnect`,async()=>{
  vi.stubGlobal("fetch",vi.fn(async(url:string,init?:RequestInit)=>{
    const payload=String(url).endsWith("sign-in")?{attempt_id:"fixture",authorization_url:"https://openrouter.ai/auth?fixture"}:String(url).includes("attempts/")?{status}:{settings,spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}};
    return new Response(JSON.stringify(payload),{status:200});
  }));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[]}/>);
  fireEvent.click(screen.getByRole("button",{name:"Connect OpenRouter"}));
  await screen.findByText(status);
  expect(screen.getByRole("button",{name:"Connect OpenRouter"})).toBeEnabled();
});

it("keeps a manual sign-in link after browser launch fails and can cancel",async()=>{
  vi.stubGlobal("fetch",vi.fn(async(url:string)=>{
    const path=String(url);
    const payload=path.endsWith("sign-in")?{attempt_id:"fixture",authorization_url:"https://openrouter.ai/auth?fixture"}:path.endsWith("open-browser")?{detail:"Open the provided sign-in link in your browser."}:path.includes("attempts/")?{status:"waiting"}:{settings,spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}};
    return new Response(JSON.stringify(payload),{status:path.endsWith("open-browser")?400:200});
  }));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[]}/>);
  fireEvent.click(screen.getByRole("button",{name:"Connect OpenRouter"}));
  const link=await screen.findByRole("link",{name:"Continue in your browser"});
  expect(link).toHaveAttribute("href","https://openrouter.ai/auth?fixture");
  await screen.findByText("Open the provided sign-in link in your browser.");
  fireEvent.click(screen.getByRole("button",{name:"Cancel"}));
  await waitFor(()=>expect(screen.queryByRole("link")).not.toBeInTheDocument());
});

for(const [locale,title,session] of [
  ["en","Cloud services","This connection is available"],
  ["it","Servizi cloud","Questa connessione è disponibile"],
  ["de","Cloud-Dienste","Diese Verbindung ist nur"],
  ["es","Servicios en la nube","Esta conexión está disponible"],
  ["fr","Services cloud","Cette connexion est disponible"],
] as const) it(`explains session storage and missing accounts (${locale})`,async()=>{
  vi.stubGlobal("fetch",vi.fn(async()=>new Response(JSON.stringify({settings:{...settings,asr_provider:"groq",asr_connection_id:"deleted"},spending:{spent_usd:0,reserved_usd:0,unresolved_requests:[]}}))));
  const conn=record("session","openrouter");conn.provider_metadata={persistent:false};
  renderWithProviders(<CloudSettingsPanel locale={locale} connections={[conn]}/>);
  expect(screen.getByRole("region",{name:title})).toBeInTheDocument();
  expect(screen.getByText(new RegExp(session))).toBeInTheDocument();
  await screen.findByRole("button",{name:({en:"Remove unavailable accounts",it:"Rimuovi account non disponibili",de:"Nicht verfügbare Konten entfernen",es:"Eliminar cuentas no disponibles",fr:"Retirer les comptes indisponibles"})[locale]});
  const removeLabels={en:"Remove unavailable accounts",it:"Rimuovi account non disponibili",de:"Nicht verfügbare Konten entfernen",es:"Eliminar cuentas no disponibles",fr:"Retirer les comptes indisponibles"};
  fireEvent.click(await screen.findByRole("button",{name:removeLabels[locale]}));
  await waitFor(()=>expect(screen.queryByRole("button",{name:removeLabels[locale]})).not.toBeInTheDocument());
});

for (const locale of ["en", "it"] as const) {
  it(`keeps the paid backup selected while it is the main account (${locale})`, async () => {
    const backup = { ...record("Bravo", "openrouter"), is_default: true };
    const other = record("Alpha", "openrouter");
    const server = { ...settings, fallback_connection_id: "Bravo", paid_fallback_enabled: true,
      openrouter_modes: { Bravo: "paid" } };
    const saved: CloudSettings[] = [];
    vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.method === "PUT") saved.push(JSON.parse(String(init.body)));
      return Response.json({ settings: server, spending: { spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } });
    }));
    const view = renderWithProviders(<CloudSettingsPanel locale={locale} connections={[other, backup]} />);
    const notice = locale === "en" ? /Bravo is your main account/ : /Bravo è il tuo account principale/;
    expect(await screen.findByText(notice)).toBeVisible();
    const selector = screen.getAllByRole("combobox").at(-1)!;
    expect(selector).toHaveValue("Bravo");
    expect(screen.getByRole("checkbox")).toBeChecked();
    fireEvent.click(screen.getByRole("checkbox"));
    expect(screen.queryByText(notice)).toBeNull();
    expect(selector).toHaveValue("Bravo");
    fireEvent.click(screen.getByRole("checkbox"));
    expect(screen.getByText(notice)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: locale === "en" ? "Save cloud settings" : "Salva impostazioni cloud" }));
    await waitFor(() => expect(saved).toEqual([server]));
    view.rerender(<CloudSettingsPanel locale={locale}
      connections={[{ ...other, is_default: true }, { ...backup, is_default: false }]} />);
    expect(screen.queryByText(notice)).toBeNull();
    expect(selector).toHaveValue("Bravo");
    expect(within(selector).queryByRole("option", { name: /Alpha/ })).toBeNull();
    expect(screen.getByRole("checkbox")).toBeChecked();
  });
}

for (const locale of ["en", "it"] as const) {
  const itMode = locale === "it";
  it(`keeps free access and practice available without inventing spending totals (${locale})`, async () => {
    let saved = { ...settings, openrouter_modes: { source: "paid" } };
    const practice = vi.fn();
    vi.stubGlobal("fetch", vi.fn(async (_url, init) => {
      if (init?.method === "PUT") saved = JSON.parse(init.body);
      return Response.json({ settings: saved, spending: { status: "unreadable" } });
    }));
    renderWithProviders(<CloudSettingsPanel locale={locale} connections={[record("source", "openrouter")]} onPracticeOnly={practice} />);
    expect(await screen.findByText(itMode ? /feedback a pagamento è sospeso/i : /paid feedback is paused/i)).toBeVisible();
    expect(screen.queryByText(/0\.00 \/ 0\.00/)).toBeNull();
    expect(screen.getByRole("spinbutton")).toBeEnabled();
    fireEvent.change(screen.getByRole("combobox", { name: /OpenRouter.*source/ }), { target: { value: "free" } });
    fireEvent.click(screen.getByRole("button", { name: itMode ? "Salva impostazioni cloud" : "Save cloud settings" }));
    await waitFor(() => expect(saved.openrouter_modes.source).toBe("free"));
    fireEvent.click(screen.getByRole("button", { name: itMode ? "Esercitati senza feedback" : "Practise without feedback" }));
    expect(practice).toHaveBeenCalledOnce();
  });

  it(`confirms a fresh spending record and refreshes Tutor readiness (${locale})`, async () => {
    const restart = vi.fn();
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/spending/restart")) restart(init?.method, JSON.parse(String(init?.body)));
      const ready = Boolean(restart.mock.calls.length);
      if (url.includes("/readiness")) return Response.json({ ready, checks: [] });
      return Response.json({ settings, spending: ready
        ? { status: "ok", spent_usd: 0, reserved_usd: 0, unresolved_requests: [] } : { status: "unreadable" } });
    }));
    const Checklist = () => <output>{useReadiness("openrouter").data?.ready ? "ready" : "blocked"}</output>;
    const { queryClient } = renderWithProviders(<><LocalDraftConfirmation locale={locale} /><Checklist />
      <CloudSettingsPanel locale={locale} connections={[]} /></>);
    const key = ["runtime", "resume-sharing", "saved"];
    queryClient.setQueryData(key, { available: false });
    const button = await screen.findByRole("button", { name: itMode ? "Inizia un nuovo registro delle spese" : "Start a new spending record" });
    fireEvent.click(button);
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent(itMode ? /questo mese.*limite.*fornitore/ : /this month.*limit.*provider/);
    expect(screen.getByTestId("local-confirm-cancel")).toHaveFocus();
    fireEvent.keyDown(dialog, { key: "Escape" });
    expect(restart).not.toHaveBeenCalled();
    fireEvent.click(button);
    fireEvent.click(await screen.findByTestId("local-confirm-accept"));
    expect(await screen.findByText("ready")).toBeVisible();
    expect(restart).toHaveBeenCalledExactlyOnceWith("POST", { confirmed: true });
    expect(queryClient.getQueryState(key)?.isInvalidated).toBe(true);
    expect(await screen.findByText(/0\.00 \/ 0\.00/)).toBeVisible();
    expect(button).not.toBeInTheDocument();
  });

  it(`refreshes the checklist, sharing and resume after reconciliation (${locale})`, async () => {
    let ready = false;
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      if (url.includes("/readiness")) return Response.json({ ready, checks: [] });
      if (url.includes("/sharing")) return Response.json(ready
        ? { available: true, audio: { local: true }, analysis: { provider: "ollama", model: "fixture" } }
        : { available: false, tutor: { action: "review_limit" } });
      if (url.endsWith("/reconcile")) ready = true;
      return Response.json({ settings, spending: { status: "ok", spent_usd: 0, reserved_usd: ready ? 0 : 5,
        unresolved_requests: ready ? [] : ["pending"] } });
    }));
    const Checklist = () => <output>{useReadiness("openrouter").data?.ready ? "ready" : "blocked"}</output>;
    const { queryClient } = renderWithProviders(<><Checklist /><CloudSettingsPanel locale={locale} connections={[]} /></>);
    const key = ["runtime", "resume-sharing", "saved"];
    queryClient.setQueryData(key, { available: false });
    await screen.findByRole("link", { name: itMode ? "Controlla il limite" : "Review limit" });
    fireEvent.change(screen.getByLabelText(/^(Costo confermato|Provider-confirmed)/), { target: { value: "1" } });
    fireEvent.click(screen.getByLabelText(/^(Ho verificato|I checked)/));
    fireEvent.click(screen.getByRole("button", { name: itMode ? "Riconcilia spesa" : "Reconcile spending" }));
    expect(await screen.findByText("ready")).toBeVisible();
    await waitFor(() => expect(screen.queryByRole("link")).toBeNull());
    expect(queryClient.getQueryState(key)?.isInvalidated).toBe(true);
  });
}

it("offers retry for a spending I/O error", async () => {
  let unavailable = true;
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ settings, spending: unavailable
    ? { status: "unavailable" } : { status: "ok", spent_usd: 1, reserved_usd: 0, unresolved_requests: [] } })));
  renderWithProviders(<CloudSettingsPanel locale="en" connections={[]} />);
  const retry = await screen.findByRole("button", { name: "Retry loading" });
  expect(screen.queryByRole("button", { name: "Start a new spending record" })).toBeNull();
  unavailable = false;
  fireEvent.click(retry);
  expect(await screen.findByText(/1\.00 \/ 0\.00/)).toBeVisible();
});

it("retries loading after a failed repair without repeating the reset", async () => {
  const post = vi.fn();
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (url.endsWith("/spending/restart")) {
      post();
      return Response.json({ detail: "file access error" }, { status: 503 });
    }
    return Response.json({ settings, spending: { status: "unreadable" } });
  }));
  renderWithProviders(<><LocalDraftConfirmation locale="it" /><CloudSettingsPanel locale="it" connections={[]} /></>);
  const restart = { name: "Inizia un nuovo registro delle spese" };
  fireEvent.click(await screen.findByRole("button", restart));
  fireEvent.click(await screen.findByTestId("local-confirm-accept"));
  expect(await screen.findByText(/Verifica che l’app possa salvare/)).toBeVisible();
  expect(screen.queryByRole("button", restart)).toBeNull();
  const retry = screen.getByRole("button", { name: /Riprova/ });
  await waitFor(() => expect(retry).toBeEnabled());
  fireEvent.click(retry);
  expect(await screen.findByRole("button", restart)).toBeVisible();
  expect(post).toHaveBeenCalledOnce();
});
