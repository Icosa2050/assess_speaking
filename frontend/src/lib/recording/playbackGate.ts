import { useSyncExternalStore } from "react";

// Output reconfiguration belongs to the window and can outlive the recorder.
let notBefore = 0;
let closing: Promise<void> | null = null;
const listeners = new Set<() => void>();

export function reportPlaybackGate(closed: Promise<void>, deadline: number) {
  notBefore = Math.max(notBefore, deadline);
  closing = closed;
  listeners.forEach(update => update());
  const settled = () => {
    if (closing !== closed) return;
    closing = null;
    listeners.forEach(update => update());
  };
  void closed.then(settled, settled);
}

function subscribe(notify: () => void) {
  let timer: number | undefined;
  const update = () => {
    window.clearTimeout(timer);
    const remaining = notBefore - Date.now();
    if (!closing && remaining > 0) timer = window.setTimeout(update, remaining);
    notify();
  };
  listeners.add(update);
  update();
  return () => {
    listeners.delete(update);
    window.clearTimeout(timer);
  };
}

export const usePlaybackReady = () => useSyncExternalStore(subscribe, () => !closing && Date.now() >= notBefore);
