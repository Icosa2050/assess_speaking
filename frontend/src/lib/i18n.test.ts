import { afterEach, describe, expect, it } from "vitest";

import { flattenLocaleKeys, loadLocaleMessages, t, uiLocaleNativeName } from "@/lib/i18n";
import { SUPPORTED_UI_LOCALES } from "@/lib/state/sessionDraft";

const placeholders = (text: string) =>
  [...new Set([...text.matchAll(/\{(\w+)\}/g)].map((match) => match[1]))].sort();

describe("translation catalog integrity", () => {
  it("states the app-wide minimum age and ChatGPT guardian rule in all five locales", () => {
    expect(t("primary_setup.age_16", { locale: "en" })).toBe("Vostavo is for ages 16 and up.");
    expect(t("primary_setup.age_16", { locale: "es" })).toContain("16 años o más");
    for (const locale of SUPPORTED_UI_LOCALES) {
      expect(t("primary_setup.age_16", { locale })).not.toMatch(/^\[/);
      expect(t("chatgpt.guardian_note", { locale })).not.toMatch(/^\[/);
      expect(t("tutor.consent_under_18", { locale })).not.toMatch(/^\[/);
    }
  });
  afterEach(() => { Reflect.deleteProperty(window, "__VOSTAVO_DESKTOP__"); });
  const englishKeys = flattenLocaleKeys(loadLocaleMessages("en"));

  for (const locale of SUPPORTED_UI_LOCALES) {
    it(`${locale} preserves keys, interpolation tokens, and valid Unicode`, () => {
      expect(flattenLocaleKeys(loadLocaleMessages(locale))).toEqual(englishKeys);
      for (const key of englishKeys) {
        const text = t(key, { locale });
        expect(text.trim(), `${locale}:${key}`).not.toBe("");
        expect(placeholders(text), `${locale}:${key}`).toEqual(placeholders(t(key, { locale: "en" })));
        expect(text, `${locale}:${key}`).toBe(text.normalize("NFC"));
        expect(text, `${locale}:${key}`).not.toMatch(/\uFFFD|Ã[\u0080-\u00BF]|Â[\u0080-\u00BF]/);
      }
    });
  }

  it("keeps German diacritics instead of ASCII transliterations", () => {
    const text = [...englishKeys].map((key) => t(key, { locale: "de" })).join(" ");
    for (const character of ["ä", "ö", "ü", "ß"]) {
      expect(text).toContain(character);
    }
    expect(text).not.toMatch(/\b(?:fuer|ueber|verfuegbar|Uebung\w*|Pruef\w*|vollstaendig\w*|Oeffne\w*)\b/i);
  });

  it("names the actual Submit button in each local retention message", () => {
    for (const locale of SUPPORTED_UI_LOCALES) {
      const submit = t("speak.submit", { locale });
      for (const key of ["draft.privacy", "draft.privacy_device_only", "draft.saved_on_mac", "draft.submit_uncertain"] as const) {
        expect(t(key, { locale, vars: { detail: "error" } }), `${locale}:${key}`).toContain(submit);
      }
    }
  });

  it("names every interface language in its own language", () => {
    expect(SUPPORTED_UI_LOCALES.map(uiLocaleNativeName)).toEqual([
      "English",
      "Deutsch",
      "Español",
      "Français",
      "Italiano",
    ]);
  });

  it("explains the one-time speech download in every locale", () => {
    for (const locale of SUPPORTED_UI_LOCALES) {
      expect(t("runtime_setup.section_whisper", { locale })).toMatch(/1[,.]6/);
      expect(t("runtime_setup.download_model", { locale })).toMatch(/1[,.]6/);
      expect(t("runtime_setup.whisper_guidance", { locale })).toContain("large-v3-turbo");
      expect(t("first_run.readiness_download_model", { locale })).toMatch(/1[,.]6/);
      expect(t("runtime_setup.whisper_disk_space_error", { locale })).toBeTruthy();
      expect(t("runtime_setup.whisper_downloading", { locale })).toBeTruthy();
      if (locale !== "en") expect(t("runtime_setup.whisper_downloading", { locale })).not.toBe(t("runtime_setup.whisper_downloading", { locale: "en" }));
      expect(t("runtime_setup.whisper_download_failed", { locale })).not.toContain("{detail}");
      for (const key of ["runtime_setup.whisper_download_failed", "settings.whisper_download_failed"]) {
        expect(t(key, { locale, vars: { detail: "Fetch is aborted" } })).not.toContain("Fetch is aborted");
      }
    }
  });

  it("translates the timed rehearsal workflow instead of falling back to English", () => {
    const rehearsalKeys = [...englishKeys].filter((key) => key.startsWith("rehearsal."));
    expect(rehearsalKeys.length).toBeGreaterThan(40);
    for (const locale of SUPPORTED_UI_LOCALES.filter((candidate) => candidate !== "en")) {
      const untranslated = rehearsalKeys.filter((key) => t(key, { locale }) === t(key, { locale: "en" }));
      expect(untranslated, locale).toEqual([]);
    }
  });

  it("uses desktop storage copy in all five locales and keeps browser copy for the web build", () => {
    for (const locale of SUPPORTED_UI_LOCALES) {
      expect(t("journal.body", { locale }).toLowerCase()).toContain(locale === "de" ? "browser" : locale === "fr" ? "navigateur" : locale === "es" ? "navegador" : "browser");
    }
    Object.assign(window, { __VOSTAVO_DESKTOP__: {} });
    for (const locale of SUPPORTED_UI_LOCALES) {
      for (const key of ["journal.body", "your_data.fresh_intro", "your_data.fresh_replaced", "rehearsal.saved", "rehearsal.saved_notice", "speak.audio_input", "settings.support_bundle_download_started"]) {
        expect(t(key, { locale }), `${locale}:${key}`).not.toMatch(/browser|navigateur|navegador/i);
      }
      expect(t("rehearsal.locked", { locale })).not.toMatch(/tab|onglet|scheda|pestaña/i);
    }
  });

  it("does not show Markdown backticks or the obsolete Runtime Setup name", () => {
    for (const locale of SUPPORTED_UI_LOCALES) {
      for (const key of englishKeys) {
        expect(t(key, { locale }), `${locale}:${key}`).not.toContain("`");
      }
    }
    expect(t("diagnostics.whisper_warning_detail", { locale: "en" })).toContain("Set up local AI");
  });

  it("preserves accented user input when interpolating translated messages", () => {
    for (const locale of SUPPORTED_UI_LOCALES) {
      const translated = t("common.session_summary", {
        locale,
        vars: {
          session_id: "übung-1",
          speaker_id: "Müller · François · José · Niccolò",
          ui_locale: locale,
          learning_language: "Français",
          cefr: "B1",
        },
      });
      expect(translated).toContain("Müller · François · José · Niccolò");
      expect(translated).toContain("Français");
      expect(translated).not.toMatch(/\{\w+\}/);
    }
  });
});
