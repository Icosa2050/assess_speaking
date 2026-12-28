import { useLayoutEffect, useSyncExternalStore } from "react";

import type { FeedbackMode } from "@/lib/api/types";

let owners = 0;
const listeners = new Set<() => void>();
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
};
export const hasTake = () => owners > 0;
// A choice can finish after the learner leaves Setup or Settings and starts recording.
// The bridge reads the latest saved intent on release.
export function applyModeWhenIdle(setMode: (mode: FeedbackMode) => void, mode: FeedbackMode) {
  if (!hasTake()) setMode(mode);
}
export const useTakeActive = () => useSyncExternalStore(subscribe, hasTake);

// A route owns its guard only until the take is released or the route unmounts.
export function useTakeGuard(active: boolean) {
  useLayoutEffect(() => {
    if (!active) return;
    owners++;
    listeners.forEach(notify => notify());
    return () => {
      owners--;
      listeners.forEach(notify => notify());
    };
  }, [active]);
}
