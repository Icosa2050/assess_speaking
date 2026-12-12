import { expect, test as base, type Page, type TestInfo } from "@playwright/test";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { capture, downloadRecording, playAndSeek, retainJson, sha256 } from "./workflowEvidence";
import { calibrateMicrophone } from "../journeys/microphone";
import type { AssessmentStatusResponse, JsonRecord } from "../../src/lib/api/types";

type LiveLanguage = "en" | "it";
type LiveGoal = "B1" | "B2" | "C1";

const englishClosing = "This experience taught me that small details matter when people try to understand each other. I listened carefully, asked questions when I was confused, and wrote down useful words at the end of the day. I still make mistakes when I speak quickly, but I want to improve. Next time I will explain my ideas more clearly and give examples so other people can follow my story.";
const italianClosing = "Questa esperienza mi ha insegnato che i piccoli dettagli contano quando le persone cercano di capirsi. Ho ascoltato con attenzione, ho fatto domande quando non capivo e ho scritto alcune parole utili alla fine della giornata. Faccio ancora errori quando parlo troppo in fretta, ma voglio migliorare. La prossima volta spiegherò le mie idee con più chiarezza e darò esempi semplici.";

// Text is stored in the repository; macOS voice output exists only during an opt-in live test.
const liveSpeech: Record<LiveLanguage, Record<LiveGoal, string>> = {
  en: {
    B1: `Last summer I go to Rome with my cousin. We stay in a small hotel near the station. On the first morning there was many people in the street. I buyed two tickets for the museum. We walked through the old city and I took many photos. In the afternoon it started to rain, so we went into a cafe and ordered soup. The next day we visited a park, talked with a local guide, and watched the sunset. I liked the food and the buildings very much. ${englishClosing}`,
    B2: `Working from home have changed how my team plans our schedule. Last month we decides to meet online every morning. There was many messages, and sometimes I did not understood the task. I prepared a quiet desk and wrote notes after each call. One colleague preferred the office because discussions were easier there. Another colleague liked working from home because she could spend less time on trains. We compared the two options and agreed to meet in person twice each month. ${englishClosing}`,
    C1: `During a public meeting about digital platforms, the moderator ask everyone to explain their view. There was many opinions about privacy and free speech. Some participants says that public rules should be stricter, while others wanted people to decide for themselves. I tried to explain why clear information matters before anyone agrees to share personal data. The discussion became lively, but most speakers listened respectfully. At the end we wrote down the points we agreed on and the questions we still needed to answer. ${englishClosing}`,
  },
  it: {
    B1: `L'estate scorsa ho andato a Roma con mia cugina. Abbiamo dormito in un piccolo albergo vicino alla stazione. La prima mattina c'era tante persone per strada e abbiamo camminato nel centro. Ho comprato due gelato e poi ho prenduto molte fotografie davanti al museo. Nel pomeriggio ha iniziato a piovere, quindi siamo entrati in un bar e abbiamo ordinato una zuppa. Il giorno dopo abbiamo visitato un parco, parlato con una guida e guardato il tramonto. Mi sono piaciuti il cibo e gli edifici. ${italianClosing}`,
    B2: `Da un anno lavoro da casa insieme al mio gruppo. La settimana scorsa io ha partecipato a molte riunioni online. C'era tante persone nelle chiamate e qualche volta non capivo le istruzioni. I miei colleghi scrive messaggi durante il giorno e io rispondo quando finisco un compito. Una collega preferisce l'ufficio perché può parlare con tutti più facilmente. Un altro collega preferisce casa perché perde meno tempo sui treni. Abbiamo deciso di incontrarci di persona due volte alla settimana. ${italianClosing}`,
    C1: `Durante un dibattito pubblico sulle piattaforme digitali, il moderatore hanno chiesto a tutti di spiegare la propria opinione. C'era tante persone con idee diverse sulla privacy e sulla libertà di parola. Alcuni partecipanti dice che servono regole più chiare, mentre altri volevano lasciare più scelta agli utenti. Ho spiegato perché le informazioni devono essere comprensibili prima che una persona condivida i suoi dati. La discussione è diventata vivace, ma quasi tutti hanno ascoltato con rispetto. Alla fine abbiamo scritto le questioni ancora aperte. ${italianClosing}`,
  },
};

// Per-test Chromium capture sources allow English/Italian WAVs to exercise real MediaRecorder.
const test = base.extend<{ speechFile: string; speechSample: string; speechPage: Page }>({
  speechFile: ["", { option: true }],
  speechSample: async ({ speechFile, locale }, use) => {
    if (!speechFile || process.platform !== "darwin") { await use(speechFile); return; }
    // Checked-in CEFR WAVs are shorter than the backend's 30-second minimum.
    // Generate speech only for this run, and remove both voice-output files afterward.
    const goal = path.basename(path.dirname(speechFile)) as LiveGoal;
    const language = locale as LiveLanguage;
    const script = liveSpeech[language]?.[goal];
    if (!script) throw new Error(`Missing synthetic live speech for ${language} ${goal}`);
    const directory = mkdtempSync(path.join(tmpdir(), "vostavo-live-speech-"));
    const aiff = path.join(directory, "speech.aiff");
    const wav = path.join(directory, "speech.wav");
    try {
      execFileSync("/usr/bin/say", ["-v", language === "it" ? "Alice" : "Samantha", "-r", "120", "-o", aiff, script], { timeout: 30_000 });
      execFileSync("/usr/bin/afconvert", ["-f", "WAVE", "-d", "LEI16@16000", aiff, wav], { timeout: 30_000 });
      const durationSec = (statSync(wav).size - 44) / 32_000;
      if (durationSec < 35) throw new Error(`Synthetic live speech is only ${durationSec.toFixed(1)} seconds; 35 seconds required`);
      await use(wav);
    } finally { rmSync(directory, { recursive: true, force: true }); }
  },
  speechPage: async ({ playwright, baseURL, locale, speechSample }, use, testInfo) => {
    const browser = await playwright.chromium.launch({ headless: true, args: [
      // Decode/play against Chromium's null output sink on headless Macs.
      // Playback time and seeking remain asserted; microphone capture is real.
      "--disable-audio-output",
      "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
      ...(speechSample ? [`--use-file-for-fake-audio-capture=${speechSample}%noloop`] : []),
    ] });
    const context = await browser.newContext({ baseURL, locale, permissions: ["microphone"], acceptDownloads: true });
    try { await use(await context.newPage()); }
    finally {
      // The config starts tracing; retain this custom context before closing it.
      const trace = testInfo.outputPath("browser-trace.zip");
      await context.tracing.stop({ path: trace });
      await testInfo.attach("browser-trace", { path: trace, contentType: "application/zip" });
      await browser.close();
    }
  },
});

const backend = `http://127.0.0.1:${process.env.VOSTAVO_LIVE_BACKEND_PORT || "8816"}`;
const provider = process.env.LOCAL_E2E_PROVIDER || "ollama";
if (!["ollama", "lmstudio", "openrouter"].includes(provider)) throw new Error(`Unsupported live provider: ${provider}`);
const providerChoice = provider === "openrouter" ? "openrouter" : `${provider}_local`;
const providerName = provider === "lmstudio" ? "LM Studio" : provider === "openrouter" ? "OpenRouter" : "Ollama";
const endpoint = process.env.LOCAL_E2E_BASE_URL || ({
  lmstudio: "http://127.0.0.1:1234/v1", ollama: "http://127.0.0.1:11434/v1", openrouter: "https://openrouter.ai/api/v1",
}[provider]!);
const model = process.env.LOCAL_E2E_MODEL || (provider === "lmstudio" ? "qwen2.5-3b-instruct" : provider === "openrouter" ? "mistralai/mistral-small-3.2-24b-instruct" : process.env.OLLAMA_E2E_MODEL || "qwen3.5:4b");
const alternateModel = process.env.LOCAL_E2E_ALTERNATE_MODEL || model;
const whisper = process.env.OLLAMA_E2E_WHISPER || "large-v3";
const alternateWhisper = process.env.LIVE_E2E_ALTERNATE_WHISPER || "tiny";
const allowGuardedFallback = process.env.LIVE_E2E_ALLOW_GUARDED_FALLBACK === "1";
const root = fileURLToPath(new URL("../../..", import.meta.url));

async function saveSettings(page: Page, language: string, selectedModel: string, selectedWhisper: string) {
  await page.locator('a[href="/settings"]').click();
  await expect(page.getByTestId("settings.connection_id")).not.toHaveValue("");
  await page.getByTestId("settings.ui_locale").selectOption(language);
  await page.getByTestId("settings.whisper_model").selectOption(selectedWhisper);
  const preferencesSaved = page.waitForResponse(r => new URL(r.url()).pathname === "/v1/runtime/preferences" && r.request().method() === "PATCH");
  await page.getByTestId("settings.save_preferences").click();
  expect((await preferencesSaved).ok()).toBeTruthy();
  await page.getByTestId("settings.connection_row_edit").click();
  await expect(page.getByTestId("runtime_connection.model")).toHaveValue(model);
  await page.getByTestId("runtime_connection.model").fill(selectedModel);
  const pending = page.waitForResponse(r => new URL(r.url()).pathname === "/v1/runtime/settings" && r.request().method() === "PUT");
  await page.getByTestId("runtime_connection.save_connection").click();
  const saved = await pending;
  expect(saved.ok()).toBeTruthy();
  expect((await saved.json()).whisper_model).toBe(selectedWhisper);
}

async function resetModelSettings(page: Page) {
  // Every case has its own browser but shares the isolated provider's saved app data.
  await page.goto("/settings");
  await expect(page.getByTestId("settings.connection_id")).not.toHaveValue("");
  await page.getByTestId("settings.connection_row_edit").click();
  await page.getByTestId("runtime_connection.model").fill(model);
  const pending = page.waitForResponse(r => new URL(r.url()).pathname === "/v1/runtime/settings" && r.request().method() === "PUT");
  await page.getByTestId("runtime_connection.save_connection").click();
  expect((await pending).ok()).toBeTruthy();
}

async function labelAttempt(page: Page, label: string) {
  const disclosure = page.getByTestId("speak.optional_context");
  if (await disclosure.count()) {
    await disclosure.locator("summary").click();
    await page.getByTestId("speak.label").fill(label);
  }
}

async function retainStatus(page: Page, testInfo: TestInfo, name: string, status: unknown) {
  await retainJson(testInfo, name, status);
  await capture(page, testInfo, name);
}

const cases = [
  { goal: "B1", file: "travel_story.wav", en: "My last trip", it: "Il mio ultimo viaggio" },
  { goal: "B2", file: "remote_work.wav", en: "Advantages and disadvantages of remote work", it: "Vantaggi e svantaggi del lavoro da remoto" },
  { goal: "C1", file: "public_debate.wav", en: "Public debate and digital platforms", it: "Dibattito pubblico e piattaforme digitali" },
];

test(`${providerName} setup discovers the installed model and saves its connection`, async ({ speechPage: page, request }, testInfo) => {
  if (provider === "openrouter") {
    // Bootstrap through the real backend outside traced Playwright requests. The
    // key stays out of browser inputs/artifacts and the OS keychain; normal UI
    // connection testing/saving below then uses the backend's process-only store.
    const key = process.env.OPENROUTER_API_KEY;
    expect(Boolean(key), "OpenRouter needs its own assessment credential").toBe(true);
    const response = await fetch(`${backend}/v1/runtime/settings`, { method: "PUT",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ui_locale: "en", whisper_model: whisper,
        connection: { provider_choice: "openrouter", model, base_url: endpoint, api_key: key, label: "Isolated live OpenRouter" } }),
    });
    expect(response.ok, `Cloud credential bootstrap HTTP ${response.status}`).toBe(true);
  }
  await page.goto("/runtime-setup");
  if (provider === "openrouter") {
    await expect(page.getByTestId("runtime_connection.provider")).toHaveValue("openrouter");
    await expect(page.getByTestId("runtime_connection.model")).toHaveValue(model);
  }
  await page.getByTestId("runtime_connection.provider").selectOption(providerChoice);
  await page.getByTestId("runtime_connection.base_url").fill(endpoint);
  if (provider !== "openrouter") {
    await page.getByTestId("runtime_setup.detect_local_models").click();
    // Local connection checks allow 30 seconds for model cold starts.
    await expect(page.getByRole("combobox", { name: "Detected local models" })).toBeVisible({ timeout: 35_000 });
    await page.getByRole("combobox", { name: "Detected local models" }).selectOption(model);
  }
  await page.getByTestId("runtime_connection.model").fill(model);
  await page.getByRole("combobox", { name: "Whisper model", exact: true }).selectOption(whisper);
  const resultPromise = page.waitForResponse(response => new URL(response.url()).pathname === "/v1/runtime/settings/test-connection");
  await page.getByTestId("runtime_connection.test_connection").click();
  const response = await resultPromise;
  expect(response.ok()).toBeTruthy();
  expect((await response.json()).discovered_models).toContain(model);
  const savePromise = page.waitForResponse(r => new URL(r.url()).pathname === "/v1/runtime/settings" && r.request().method() === "PUT");
  await page.getByTestId("runtime_connection.save_connection").click();
  expect((await savePromise).ok()).toBeTruthy();
  const health = await request.get(`${backend}/v1/health`);
  expect(health.ok()).toBeTruthy();
  await retainJson(testInfo, "health", await health.json());
  await capture(page, testInfo, "provider-setup");
});

for (const language of ["en", "it"] as const) {
  test.describe(language, () => {
    test.skip(process.platform !== "darwin", "Opt-in speech generation requires macOS say and afconvert");
    test.use({ locale: language });
    for (const item of cases) {
      test.describe(item.goal, () => {
      const fixtureSample = path.join(root, "samples/cefr", language, item.goal, item.file);
      test.use({ speechFile: fixtureSample });
      test(`${language} ${item.goal}: real Whisper + ${providerName} feedback${allowGuardedFallback ? " or guarded validation fallback" : ""}, saved history${item.goal === "B1" ? " and retry" : ""}`, async ({ speechPage: page, speechSample: sample, request }, testInfo) => {
        expect(path.basename(testInfo.config.configFile || "")).toBe("playwright.ollama.config.ts");
        const modelsResponse = await request.get(`${endpoint}/models`);
        expect(modelsResponse.ok(), `${providerName} must be running`).toBeTruthy();
        expect((await modelsResponse.json()).data).toEqual(expect.arrayContaining([expect.objectContaining({ id: model })]));
        const cached = await request.get(`${backend}/v1/runtime/whisper-models/${whisper}`);
        expect((await cached.json()).cached, "Download Whisper before running this offline-ASR test").toBe(true);
        await resetModelSettings(page);
        await saveSettings(page, language, model, whisper);
        await capture(page, testInfo, "analysis-settings");
        await page.goto("/session-setup");
        await page.getByTestId("setup.speaker_id").fill(`live-${language}-${item.goal}`);
        await page.getByTestId("setup.customize_details").click();
        await page.getByTestId("setup.learning_language").selectOption(language);
        await page.getByTestId("setup.cefr").selectOption(item.goal);
        await page.getByTestId("setup.advanced_topic").click();
        await page.getByTestId("setup.custom_theme").fill(item[language]);
        await page.getByTestId("setup.duration").selectOption("90");
        await page.getByTestId("setup.continue").click();
        await capture(page, testInfo, "session-setup");
        let parent = "";
        let firstPayload: JsonRecord | undefined;
        let firstSession = "";
        let firstPrompt = "";
        for (let attempt = 0; attempt < (item.goal === "B1" ? 2 : 1); attempt++) {
          const selectedWhisper = attempt ? alternateWhisper : whisper;
          const selectedModel = attempt ? alternateModel : model;
          const sameAnalysis = selectedWhisper === whisper && selectedModel === model;
          if (attempt) {
            // Change runtime through the UI while preserving the retry draft in memory.
            await saveSettings(page, language, selectedModel, selectedWhisper);
            await capture(page, testInfo, "changed-analysis-settings");
            await page.getByTestId("settings.return").click();
            await expect(page).toHaveURL(/\/speak$/);
            await page.getByTestId("speak.input_mode_record").click();
            await calibrateMicrophone(page, "/speak");
            await page.getByTestId("speak.input_mode_record").click();
            await expect(page.getByTestId("speak.record_start")).toBeEnabled();
            await page.getByTestId("speak.record_start").click();
            await expect(page.getByTestId("speak.record_stop")).toBeVisible();
            // This is real elapsed MediaRecorder input, supplied by the generated WAV, not a beep.
            const sampleDuration = (readFileSync(sample).length - 44) / 32000;
            await page.waitForTimeout((sampleDuration + 1) * 1000);
            await page.getByTestId("speak.record_stop").click();
          } else {
            await page.getByTestId("speak.input_mode_upload").click();
            await page.getByTestId("speak.upload_input").setInputFiles(sample);
          }
          await expect(page.getByTestId("speak.submit")).toBeEnabled();
          await labelAttempt(page, `${provider}-${language}-${item.goal}-${attempt ? "recorded" : "upload"}`);
          const downloaded = await downloadRecording(page, testInfo, `attempt-${attempt + 1}-input`, attempt ? undefined : sample);
          await capture(page, testInfo, `attempt-${attempt + 1}-speak`);
          const createdPromise = page.waitForResponse(response => new URL(response.url()).pathname === "/v1/assessments" && response.request().method() === "POST");
          await page.getByTestId("speak.submit").click();
          const created = await createdPromise;
          expect(created.ok()).toBeTruthy();
          const submission = created.request().postDataJSON();
          expect(submission).toMatchObject({ provider, llm_model: selectedModel, whisper: selectedWhisper, expected_language: language, feedback_language: language, target_cefr: item.goal, retry_of_session_id: parent });
          if (attempt) expect(submission.prompt_text).toBe(firstPrompt);
          else firstPrompt = submission.prompt_text;
          const { assessment_id: id } = await created.json();
          let result: AssessmentStatusResponse | undefined;
          await expect.poll(async () => {
            const response = await request.get(`${backend}/v1/assessments/${id}`, { maxRetries: 2 });
            expect(response.ok()).toBeTruthy();
            result = await response.json();
            return result!.status;
          }, { timeout: 420_000, intervals: [1000, 3000, 5000] }).not.toMatch(/^(queued|running)$/);
          await retainJson(testInfo, `attempt-${attempt + 1}-submission`, submission);
          await retainJson(testInfo, `attempt-${attempt + 1}-status`, result);
          expect(result?.status, JSON.stringify(result?.error)).toBe("completed");
          const payload = result!.payload!;
          const report = payload.report as JsonRecord;
          await testInfo.attach(`report-${attempt + 1}`, { body: JSON.stringify(payload, null, 2), contentType: "application/json" });
          const transcript = String(payload.transcript_full || "");
          expect(transcript.split(/\s+/).length).toBeGreaterThan(10);
          if (attempt) {
            const tokens = (text: string) => new Set(text.toLowerCase().match(/\p{L}+/gu) || []);
            const original = tokens(String(firstPayload!.transcript_full));
            const recorded = tokens(transcript);
            const overlap = [...original].filter(token => recorded.has(token)).length / original.size;
            expect(overlap, "Recorded speech should preserve the supplied WAV content, rather than synthetic beeps").toBeGreaterThan(.6);
          }
          const input = report.input as JsonRecord;
          expect(input).toMatchObject({ provider, llm_model: selectedModel, whisper_model: selectedWhisper, expected_language: language, detected_language: language });
          expect(input.coaching_prompt_version).toBe("coaching_compact_v8");
          const reportWarnings = (report.warnings as string[] || []);
          const uncertain = reportWarnings.includes("transcript_uncertain");
          const rubricFallback = uncertain || (allowGuardedFallback && reportWarnings.includes("llm_invalid_schema"));
          const coachingFallback = reportWarnings.includes("coaching_unavailable");
          const assessable = (report.eligibility as JsonRecord)?.state === "assessable";
          if (report.rubric && provider !== "openrouter") expect(input.llm_inference_profile).toBe(provider === "lmstudio" ? "lmstudio_bounded_v1" : "ollama_native_schema_no_thinking_v3");
          expect(input.dry_run).not.toBe(true);
          expect(input.fixture_inference).not.toBe(true);
          expect(input.scoring_model_version).not.toBe("journey-fixture-v1");
          expect(reportWarnings).not.toContain("journey_fixture_inference");
          // This explicit functional mode never turns transport failures into passes.
          expect(reportWarnings).not.toContain("llm_unavailable");
          const scores = report.scores as JsonRecord;
          expect(Number(scores.final)).toBeGreaterThanOrEqual(1);
          expect(Number(scores.final)).toBeLessThanOrEqual(5);
          if (rubricFallback) {
            expect(report.requires_human_review).toBe(true);
            expect(report.rubric).toBeNull();
            expect(scores.llm).toBeNull();
            expect(scores.mode).toBe("deterministic_only");
            expect(Number((report.timings_ms as JsonRecord).coaching)).toBe(0);
            if (uncertain) {
              expect((input.transcript_quality as JsonRecord).status).toBe("uncertain");
              if ((input.transcript_quality as JsonRecord).trigger === "quoted_asr_evidence_uncertain") {
                expect(Number((report.timings_ms as JsonRecord).llm)).toBeGreaterThan(0);
              } else {
                expect(Number((report.timings_ms as JsonRecord).llm)).toBe(0);
              }
            } else {
              expect((report.errors as string[]).length).toBeGreaterThan(0);
              expect(Number((report.timings_ms as JsonRecord).llm)).toBeGreaterThan(0);
            }
          } else {
            expect(Number((report.timings_ms as JsonRecord).llm)).toBeGreaterThan(0);
            expect(Number((report.timings_ms as JsonRecord).coaching)).toBeGreaterThan(0);
            expect(scores.mode, JSON.stringify({ warnings: report.warnings, errors: report.errors })).toBe("hybrid");
            expect(typeof scores.llm).toBe("number");
            const rubric = report.rubric as JsonRecord;
            for (const field of ["fluency", "cohesion", "accuracy", "range", "overall"]) {
              expect(Number.isInteger(rubric[field])).toBe(true);
              expect(Number(rubric[field])).toBeGreaterThanOrEqual(1);
              expect(Number(rubric[field])).toBeLessThanOrEqual(5);
            }
          }
          await retainJson(testInfo, `attempt-${attempt + 1}-output-contract`, {
            acceptance_scope: allowGuardedFallback ? "workflow_only_with_guarded_validation_fallback" : "strict_model_output_and_workflow",
            output_contract_accepted: !rubricFallback && !coachingFallback,
            rubric_fallback: rubricFallback, coaching_fallback: coachingFallback,
            transcript_uncertain: uncertain, warnings: reportWarnings,
            linguistic_quality: "Requires separate human review",
          });
          const coaching = report.coaching as JsonRecord;
          if (!allowGuardedFallback) expect(reportWarnings).not.toContain("coaching_unavailable");
          if (rubricFallback || coachingFallback) {
            for (const field of ["coach_summary", "next_focus", "next_exercise"]) expect(String(coaching[field] || "").trim()).not.toBe("");
            expect(coaching.top_3_priorities).toHaveLength(3);
          } else {
            expect(coaching.feedback_language).toBe(language);
            expect(coaching.practice_language).toBe(language);
            for (const field of ["summary", "next_step"]) expect(String(coaching[field] || "").trim()).not.toBe("");
            expect(String(coaching.next_step)).toMatch(/90|1[.,]5/);
            expect(Array.isArray(coaching.fixes)).toBe(true);
            expect((coaching.fixes as unknown[]).length).toBeLessThanOrEqual(3);
            for (const fix of coaching.fixes as JsonRecord[]) {
              for (const field of ["you_said", "better", "why"]) expect(String(fix[field] || "").trim()).not.toBe("");
            }
          }
          if (attempt) {
            const firstReport = firstPayload!.report as JsonRecord;
            const comparableRetry = sameAnalysis && assessable && (firstReport.eligibility as JsonRecord)?.state === "assessable";
            if (comparableRetry) expect(report.progress_delta).toMatchObject({ comparison_verified: true, previous_session_id: firstSession });
            else expect(report.progress_delta).toBeNull();
          }
          await expect(page).toHaveURL(/\/review$/, { timeout: 30_000 });
          await expect(page.getByTestId("review-transcript")).toHaveValue(transcript);
          if (rubricFallback || coachingFallback) {
            if (assessable) await expect(page.getByTestId("review-general-practice-tips")).toBeVisible();
            else await expect(page.getByTestId("review-general-practice-tips")).toHaveCount(0);
          }
          if (uncertain) await expect(page.getByTestId("review-transcript-uncertain")).toBeVisible();
          await capture(page, testInfo, `attempt-${attempt + 1}-review`);
          const session = String(report.session_id);
          if (!attempt) { firstPayload = payload; firstSession = session; }
          const detail = await (await request.get(`${backend}/v1/history/${session}`)).json();
          expect(detail.payload.report.coaching).toEqual(coaching);
          expect(detail.payload.meta.practice).toMatchObject({ goal: item.goal, retry_of_session_id: parent, prompt_text: firstPrompt });
          expect(detail.payload.meta.practice).toMatchObject({ provider, model: selectedModel, whisper_model: selectedWhisper });
          const history = (await (await request.get(`${backend}/v1/history`)).json()).items;
          const row = history.find((entry: { session_id: string }) => entry.session_id === session);
          expect(row.practice).toMatchObject({ model: selectedModel, whisper_model: selectedWhisper });
          expect(row.elapsed_wpm).toBeCloseTo(Number(row.word_count) * 60 / Number((report.metrics as JsonRecord).duration_sec), 1);
          if (attempt) {
            if (selectedWhisper !== whisper) expect(detail.payload.meta.practice.whisper_model).not.toBe(((firstPayload!.meta as JsonRecord).practice as JsonRecord).whisper_model);
            const oldDetail = await (await request.get(`${backend}/v1/history/${firstSession}`)).json();
            expect(oldDetail.payload.report).toEqual(firstPayload!.report);
          }
          parent = session;
          await page.getByTestId("review-action-view-history").click();
          await page.reload();
          await page.getByTestId("history-language-filter").selectOption(language);
          await expect(page.getByTestId("history-detail-caption")).toContainText(session);
          // A changed analysis/model is a distinct comparison cohort even for a linked retry.
          const firstAssessable = !attempt || ((firstPayload!.report as JsonRecord).eligibility as JsonRecord)?.state === "assessable";
          const expectedPoints = !assessable ? 0 : (attempt && (!sameAnalysis || !firstAssessable) ? 1 : attempt + 1);
          await expect(page.getByTestId("practice-progress").locator("svg circle")).toHaveCount(expectedPoints);
          if (!assessable) await expect(page.getByTestId("practice-no-estimate")).toBeVisible();
          const playbackDuration = await playAndSeek(page, `audio[src$="/${session}/audio"]`);
          expect(playbackDuration).toBeCloseTo(Number((report.metrics as JsonRecord).duration_sec), 0);
          const range = await request.get(`${backend}/v1/history/${session}/audio`, { headers: { Range: "bytes=0-63" } });
          expect(range.status()).toBe(206);
          expect((await range.body()).length).toBe(64);
          const recording = await request.get(`${backend}/v1/history/${session}/audio`);
          expect(recording.ok()).toBeTruthy();
          const retainedAudio = testInfo.outputPath(`attempt-${attempt + 1}-saved-audio${attempt ? ".webm" : ".wav"}`);
          const audioBytes = await recording.body();
          writeFileSync(retainedAudio, audioBytes);
          expect(sha256(audioBytes)).toBe(downloaded.sha256);
          await testInfo.attach(`attempt-${attempt + 1}-saved-audio`, { path: retainedAudio, contentType: attempt ? "audio/webm" : "audio/wav" });
          await retainStatus(page, testInfo, `attempt-${attempt + 1}-history`, detail);
          await retainJson(testInfo, `attempt-${attempt + 1}-evidence`, { session, provider, model: selectedModel,
            whisper: selectedWhisper, input: downloaded, source: sample, source_sha256: sha256(readFileSync(sample)),
            saved_audio_sha256: sha256(audioBytes), playbackDuration, range_bytes: 64 });
          if (item.goal === "B1" && attempt === 0) await page.getByTestId("practice-retry").click();
        }
        await page.screenshot({ path: testInfo.outputPath(`${language}-${item.goal}-live-history.png`), fullPage: true });
      });
      });
    }
  });
}
