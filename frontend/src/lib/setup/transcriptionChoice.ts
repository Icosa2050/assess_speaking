const preference = "vostavo.transcription.v1";
type Choice = "local" | "online" | "defer";
let session: Choice | undefined;
export function choice(): Choice {
  try {
    const saved = session ?? localStorage.getItem(preference);
    return saved === "online" || saved === "defer" ? saved : "local";
  } catch { return session ?? "local"; }
}
export function remember(value: Choice) {
  try { localStorage.setItem(preference, value); session = undefined; }
  catch { session = value; }
}
