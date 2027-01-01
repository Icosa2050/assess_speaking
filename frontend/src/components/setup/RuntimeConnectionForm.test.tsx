import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RuntimeConnectionForm } from "./RuntimeConnectionForm";
vi.mock("@/lib/setup/tutorCapabilities", () => ({ LOCAL_TUTOR_ENABLED: true,
  isLocalTutorConnection: (connection: { provider_choice: string; base_url?: string } | null) =>
    connection?.provider_choice === "ollama_local" || connection?.provider_choice === "lmstudio_local" ||
    /^http:\/\/(?:localhost|127\.0\.0\.1)(?::|\/)/.test(connection?.base_url || "") }));

const models = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"];
afterEach(cleanup);

describe("OpenRouter Tutor model setup", () => {
  const draft = { label: "Tutor", base_url: "https://openrouter.ai/api/v1", provider_choice: "openrouter", model: "google/gemini-3.8-flash" };

  it.each(["en", "it"] as const)("shows the connection-test charge note for billable models (%s)", locale => {
    const note = locale === "it" ? "Provare un modello a pagamento può comportare un piccolo addebito."
      : "Testing a paid model can cost a small amount.";
    const props = { locale, initialDraft: draft, initialSecretState: "present" as const,
      onTest: vi.fn(), onSave: vi.fn() };
    const { rerender } = render(<RuntimeConnectionForm {...props} />);
    expect(screen.getByText(note)).toBeVisible();
    rerender(<RuntimeConnectionForm {...props} initialDraft={{ ...draft, model: "vendor/model:free" }} />);
    expect(screen.queryByText(note)).not.toBeInTheDocument();
    for (const [provider_choice, base_url] of [
      ["groq", "https://api.groq.com/openai/v1"], ["xai", "https://api.x.ai/v1"],
      ["openai_compatible", "https://school.example/v1"],
    ]) {
      cleanup();
      render(<RuntimeConnectionForm {...props} initialDraft={{ ...draft, provider_choice, base_url, model: "vendor/model" }} />);
      expect(screen.getByText(note)).toBeVisible();
    }
    cleanup();
    render(<RuntimeConnectionForm {...props} initialDraft={{ ...draft,
      provider_choice: "openai_compatible", base_url: "http://127.0.0.1:1234/v1" }} />);
    expect(screen.queryByText(note)).not.toBeInTheDocument();
  });

  it.each(["en", "it"] as const)("warns when testing a remote connection with model discovery (%s)", locale => {
    const onTest = vi.fn();
    const note = locale === "it" ? "Provare un modello a pagamento può comportare un piccolo addebito."
      : "Testing a paid model can cost a small amount.";
    const props = { locale, initialSecretState: "present" as const, onTest, onSave: vi.fn() };
    const { rerender } = render(<RuntimeConnectionForm {...props} initialDraft={{ ...draft,
      provider_choice: "openai_compatible", base_url: "https://school.example/v1", model: "" }} />);
    expect(screen.getByText(note)).toBeVisible();
    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    expect(onTest).toHaveBeenCalledWith(expect.objectContaining({ model: "" }));
    rerender(<RuntimeConnectionForm {...props} initialDraft={{ ...draft,
      provider_choice: "openai_compatible", base_url: "http://127.0.0.1:1234/v1", model: "" }} />);
    expect(screen.queryByText(note)).not.toBeInTheDocument();
  });

  it("keeps an existing local provider selected in development mode", () => {
    render(<RuntimeConnectionForm locale="en" initialDraft={{ connection_id: "saved-local", label: "Local Tutor",
      base_url: "http://localhost:11434/v1", provider_choice: "ollama_local", model: "fixture-model" }}
      initialSecretState="absent" onTest={vi.fn()} onSave={vi.fn()} />);
    const provider = screen.getByTestId("runtime_connection.provider");
    expect(provider).toHaveValue("ollama_local");
    expect(within(provider).getByRole("option", { name: /Ollama local/i })).toBeInTheDocument();
  });

  it("restores the adult cloud draft after the temporary local age-gate draft", () => {
    const props = { locale: "en" as const, initialDraft: draft, initialSecretState: "absent" as const,
      onTest: vi.fn(), onSave: vi.fn() };
    const { rerender } = render(<RuntimeConnectionForm {...props} accountRoutesAllowed={false} />);
    expect(screen.getByTestId("runtime_connection.provider")).toHaveValue("ollama_local");
    rerender(<RuntimeConnectionForm {...props} accountRoutesAllowed />);
    expect(screen.getByTestId("runtime_connection.provider")).toHaveValue("openrouter");
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("__custom__");
    expect(screen.getByTestId("runtime_connection.custom_model")).toHaveValue("google/gemini-3.8-flash");
    expect(screen.queryByText(/gemini-3.1-pro-preview/)).not.toBeInTheDocument();
  });

  it("hides saved cloud key controls after the age gate creates a new local draft", () => {
    render(<RuntimeConnectionForm locale="en" initialDraft={{ ...draft, connection_id: "saved-cloud" }}
      initialSecretState="present" accountRoutesAllowed={false} onTest={vi.fn()} onSave={vi.fn()} />);
    expect(screen.getByTestId("runtime_connection.provider")).toHaveValue("ollama_local");
    expect(screen.getByTestId("runtime_connection.secret_state")).toHaveAttribute("data-secret-state", "absent");
    expect(screen.queryByTestId("runtime_connection.clear_saved_key")).not.toBeInTheDocument();
  });

  it("keeps custom free model IDs editable alongside the Tutor choices", () => {
    const onSave = vi.fn();
    render(<RuntimeConnectionForm locale="en" initialDraft={draft} initialSecretState="present"
      onTest={vi.fn()} onSave={onSave} />);
    const picker = screen.getByTestId("runtime_connection.model");
    expect(picker).toHaveValue("__custom__");
    expect(screen.getByTestId("runtime_connection.custom_model")).toHaveValue("google/gemini-3.8-flash");
    expect(within(picker).getByRole("option", { name: /Gemini 4 Hydrogen/ })).toBeInTheDocument();
    fireEvent.change(picker, { target: { value: "__custom__" } });
    fireEvent.change(screen.getByTestId("runtime_connection.custom_model"), { target: { value: "vendor/model:free" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(onSave).toHaveBeenCalledWith({ clearSavedSecret: false,
      draft: expect.objectContaining({ provider_choice: "openrouter", model: "vendor/model:free" }) });
  });

  it("shows a genuinely empty model after account authorization", () => {
    const onSave = vi.fn();
    render(<RuntimeConnectionForm locale="en" initialDraft={{ ...draft, model: "" }} initialSecretState="present"
      onTest={vi.fn()} onSave={onSave} />);
    const picker = screen.getByTestId("runtime_connection.model");
    expect(picker).toHaveValue("");
    expect(within(picker).getByRole("option", { name: "Choose a model" })).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(onSave).not.toHaveBeenCalled();
    expect(picker).toHaveAttribute("aria-invalid", "true");
    fireEvent.change(picker, { target: { value: "google/gemini-4-hydrogen" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(onSave).toHaveBeenCalledWith({ clearSavedSecret: false,
      draft: expect.objectContaining({ model: "google/gemini-4-hydrogen" }) });
  });

  it("keeps a detected non-Tutor model visible and editable", () => {
    const onSave = vi.fn();
    render(<RuntimeConnectionForm locale="en" initialDraft={draft} initialSecretState="present"
      detectedModels={["vendor/model:free"]} detectedModelsProvider="openrouter"
      onTest={vi.fn()} onSave={onSave} />);
    fireEvent.change(screen.getByLabelText("Detected local models"), { target: { value: "vendor/model:free" } });
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("__custom__");
    const custom = screen.getByTestId("runtime_connection.custom_model");
    expect(custom).toHaveValue("vendor/model:free");
    fireEvent.change(custom, { target: { value: "vendor/other:free" } });
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(onSave).toHaveBeenCalledWith({ clearSavedSecret: false,
      draft: expect.objectContaining({ model: "vendor/other:free" }) });
  });
});

describe("Groq feedback setup", () => {
  for (const locale of ["en", "it"] as const) {
    it(`offers Groq after opening other providers and submits each model (${locale})`, () => {
      const onTest = vi.fn();
      const onSave = vi.fn();
      render(<RuntimeConnectionForm locale={locale} initialDraft={{label:"",base_url:"",provider_choice:"ollama_local",model:"local-model",api_key:"unrelated-key"}}
        initialSecretState="absent" onTest={onTest} onSave={onSave}
        detectedModels={["whisper-large-v3", "canopylabs/orpheus-v1-english"]} detectedModelMessage="Old discovery message" />);
      const provider = screen.getByTestId("runtime_connection.provider");
      expect(within(provider).queryByRole("option", {name:/Groq/})).not.toBeInTheDocument();
      fireEvent.click(screen.getByTestId("runtime_setup.advanced_providers_toggle"));
      expect(within(provider).getByRole("option", {name:/Groq/})).toBeInTheDocument();
      fireEvent.change(provider, {target:{value:"groq"}});
      expect(screen.getByTestId("runtime_connection.api_key")).toHaveValue("");
      const picker = screen.getByTestId("runtime_connection.model");
      expect(picker.tagName).toBe("SELECT");
      expect(picker).toHaveValue(models[0]);
      expect(within(picker).getAllByRole("option").map(option => option.getAttribute("value"))).toEqual(models);
      expect(screen.queryByRole("option", {name:"whisper-large-v3"})).not.toBeInTheDocument();
      expect(screen.queryByText("Old discovery message")).not.toBeInTheDocument();
      fireEvent.change(screen.getByTestId("runtime_connection.api_key"), {target:{value:"test-only-key"}});
      for (const model of models) {
        fireEvent.change(picker, {target:{value:model}});
        fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
        fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
        expect(onTest).toHaveBeenLastCalledWith(expect.objectContaining({provider_choice:"groq",model,api_key:"test-only-key",base_url:"https://api.groq.com/openai/v1"}));
        expect(onSave).toHaveBeenLastCalledWith({clearSavedSecret:false,draft:expect.objectContaining({provider_choice:"groq",model})});
      }
    });
  }

  it("requires an explicit replacement for an unsupported saved model", () => {
    const onTest = vi.fn(); const onSave = vi.fn();
    render(<RuntimeConnectionForm locale="en" variant="settings"
      initialDraft={{label:"",base_url:"",provider_choice:"groq",model:"whisper-large-v3"}} initialSecretState="present"
      onTest={onTest} onSave={onSave} />);
    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(onTest).not.toHaveBeenCalled(); expect(onSave).not.toHaveBeenCalled();
    expect(screen.getByTestId("runtime_connection.form_status")).toHaveTextContent("Choose a supported feedback model");
    fireEvent.change(screen.getByTestId("runtime_connection.model"), {target:{value:models[1]}});
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(onSave).toHaveBeenCalledWith({clearSavedSecret:false,draft:expect.objectContaining({model:models[1],api_key:""})});
  });

  it("preserves the saved Groq selection on reopening Settings", () => {
    render(<RuntimeConnectionForm locale="it" variant="settings"
      initialDraft={{label:"",base_url:"",provider_choice:"groq",model:models[2]}} initialSecretState="present"
      onTest={vi.fn()} onSave={vi.fn()} />);
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue(models[2]);
    expect(screen.getByTestId("runtime_connection.api_key")).toHaveValue("");
  });
});

describe("Local tutor setup", () => {
  const ollamaDraft = { label: "Ollama local", base_url: "http://localhost:11434", provider_choice: "ollama_local", model: "" };

  it("refuses to save while the model is empty and marks the field as an error", () => {
    const onSave = vi.fn();
    render(<RuntimeConnectionForm locale="en" initialDraft={ollamaDraft} initialSecretState="absent" onTest={vi.fn()} onSave={onSave} />);
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(onSave).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("Enter a model name before saving.");
    const model = screen.getByTestId("runtime_connection.model");
    expect(model).toHaveAttribute("aria-invalid", "true");
    expect(model).toHaveFocus();
    expect(model).toHaveAccessibleDescription("Enter a model name before saving.");
    fireEvent.change(screen.getByTestId("runtime_connection.model"), { target: { value: "qwen3.5:4b" } });
    expect(screen.getByTestId("runtime_connection.model")).not.toHaveAttribute("aria-invalid");
    fireEvent.click(screen.getByTestId("runtime_connection.save_connection"));
    expect(onSave).toHaveBeenCalledWith({ clearSavedSecret: false, draft: expect.objectContaining({ model: "qwen3.5:4b" }) });
  });

  it("still allows an empty-model connection test so the service can be probed", () => {
    const onTest = vi.fn();
    render(<RuntimeConnectionForm locale="en" initialDraft={ollamaDraft} initialSecretState="absent" onTest={onTest} onSave={vi.fn()} />);
    fireEvent.click(screen.getByTestId("runtime_connection.test_connection"));
    expect(onTest).toHaveBeenCalledWith(expect.objectContaining({ model: "" }));
  });

  it("gives local providers local defaults, never a cloud model id", () => {
    render(<RuntimeConnectionForm locale="en" initialDraft={{ ...ollamaDraft, model: "qwen3.5:4b" }} initialSecretState="absent" onTest={vi.fn()} onSave={vi.fn()} />);
    expect(screen.getByText("Use a model installed in Ollama. We recommend qwen3.5:4b.")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("runtime_setup.advanced_providers_toggle"));
    const provider = screen.getByTestId("runtime_connection.provider");
    fireEvent.change(provider, { target: { value: "lmstudio_local" } });
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("");
    fireEvent.change(provider, { target: { value: "ollama_local" } });
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("qwen3.5:4b");
  });

  it("swaps the untouched recommended model for a detected one, and keeps it when installed", () => {
    const props = { locale: "en" as const, initialDraft: { ...ollamaDraft, model: "qwen3.5:4b" }, initialSecretState: "absent" as const, onTest: vi.fn(), onSave: vi.fn() };
    const { rerender } = render(<RuntimeConnectionForm {...props} detectedModels={["llama3.2:3b", "qwen3.5:4b"]} />);
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("qwen3.5:4b");
    rerender(<RuntimeConnectionForm {...props} detectedModels={["llama3.2:3b"]} />);
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("llama3.2:3b");
  });

  it("fills an empty model with the first detected model, the one a connection test uses", () => {
    render(<RuntimeConnectionForm locale="en" initialDraft={ollamaDraft} initialSecretState="absent" onTest={vi.fn()} onSave={vi.fn()}
      detectedModels={["llama3.2:3b", "qwen3.5:4b"]} />);
    expect(screen.getByTestId("runtime_connection.model")).toHaveValue("llama3.2:3b");
  });

  it("never replaces a model the learner typed, even the recommended one", () => {
    const detected = ["llama3.2:3b"];
    const props = { locale: "en" as const, initialDraft: { ...ollamaDraft, model: "qwen3.5:4b" }, initialSecretState: "absent" as const, onTest: vi.fn(), onSave: vi.fn() };
    const { rerender } = render(<RuntimeConnectionForm {...props} detectedModels={detected} />);
    const model = screen.getByTestId("runtime_connection.model");
    expect(model).toHaveValue("llama3.2:3b");
    // The learner pulls the recommended model and types its name before detecting again.
    fireEvent.change(model, { target: { value: "qwen3.5:4b" } });
    expect(model).toHaveValue("qwen3.5:4b");
    rerender(<RuntimeConnectionForm {...props} detectedModels={detected} />);
    expect(model).toHaveValue("qwen3.5:4b");
    // A fresh detection that still lacks it does not override the typed choice either.
    rerender(<RuntimeConnectionForm {...props} detectedModels={["llama3.2:3b", "mistral"]} />);
    expect(model).toHaveValue("qwen3.5:4b");
  });

  it("styles failures as errors and an untested save as a warning", () => {
    const props = { locale: "en" as const, initialDraft: { ...ollamaDraft, model: "qwen3.5:4b" }, initialSecretState: "absent" as const, onTest: vi.fn(), onSave: vi.fn() };
    const { rerender } = render(<RuntimeConnectionForm {...props} detectedModelTone="error" detectedModelMessage="Ollama is not running. Open the Ollama app, then try again." />);
    const detection = screen.getByTestId("runtime_connection.detected_models_status");
    expect(detection).toHaveAttribute("role", "alert");
    expect(detection).toHaveStyle({ color: "var(--color-error)" });
    rerender(<RuntimeConnectionForm {...props} status="test-failed" statusMessage="Ollama is not running." />);
    expect(screen.getByTestId("runtime_connection.form_status")).toHaveAttribute("role", "alert");
    rerender(<RuntimeConnectionForm {...props} status="saved-untested" statusMessage="Saved, but not working yet." />);
    const status = screen.getByTestId("runtime_connection.form_status");
    expect(status).toHaveAttribute("role", "status");
    expect(status).toHaveStyle({ color: "var(--color-warning)" });
  });
});
