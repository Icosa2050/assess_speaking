import capabilities from "../../../../app_core/tutor_capabilities.json" with { type: "json" };

// Test runs retain coverage for the future server/local clients. Release builds
// read the shared false capability and cannot set the development override.
export const LOCAL_TUTOR_ENABLED = import.meta.env.MODE === "test" ||
  capabilities.local_tutor === true || (import.meta.env.DEV && import.meta.env.MODE === "development" &&
    import.meta.env.VITE_DEV_LOCAL_TUTOR === "1");

export const isLocalTutorConnection = (connection: {
  provider_choice?: string; provider_key?: string; is_local?: boolean; base_url?: string;
} | null | undefined): boolean =>
  Boolean(connection && (connection.is_local === true || connection.provider_choice === "ollama_local" ||
    connection.provider_choice === "lmstudio_local" || isLocalTutorUrl(connection.base_url)));

const isLocalTutorUrl = (baseUrl?: string): boolean => {
  try {
    const host = new URL(baseUrl || "").hostname.toLowerCase().replace(/\.$/, "");
    return host === "localhost" || /^127\.(?:\d{1,3}\.){2}\d{1,3}$/.test(host) || host === "[::1]";
  } catch { return false; }
};
