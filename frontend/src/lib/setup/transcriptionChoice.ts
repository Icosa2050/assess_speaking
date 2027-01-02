import { useSyncExternalStore } from "react";
import { INTERNAL_V5 } from "@/lib/navigation";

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
  window.dispatchEvent(new Event(preference));
}

export function audioRoute() {
  // Deferring a download never opts into a different destination.
  return choice() === "online" ? "online" : "local";
}

function subscribe(update: () => void) {
  window.addEventListener(preference, update);
  window.addEventListener("storage", update);
  return () => {
    window.removeEventListener(preference, update);
    window.removeEventListener("storage", update);
  };
}

export function useSharingKey(kind: "sharing" | "resume-sharing", selection: unknown) {
  const route = useSyncExternalStore(subscribe, audioRoute);
  return ["runtime", kind, selection, ...(INTERNAL_V5 ? [route] : [])];
}
