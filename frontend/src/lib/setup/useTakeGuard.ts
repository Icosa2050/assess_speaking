import { useLayoutEffect, useSyncExternalStore } from "react";

import type { FeedbackMode } from "@/lib/api/types";

const owners = { busy: 0, held: 0 };
const listeners = new Set<() => void>();
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
};
export const takeState = () => owners.busy ? "busy" : owners.held ? "held" : "idle";
export const useTakeState = () => useSyncExternalStore(subscribe, takeState);

// A finished take can lose Tutor access, but must never acquire it before release.
export function canApplyMode(mode: FeedbackMode) {
  const phase = takeState();
  return phase === "idle" || (phase === "held" && mode === "chatgpt_handoff");
}

// A choice can finish after the learner leaves Setup or Settings and starts recording.
// The bridge reads the latest saved intent on release.
export function applyModeWhenIdle(setMode: (mode: FeedbackMode) => void, mode: FeedbackMode) {
  if (canApplyMode(mode)) setMode(mode);
}

// A route owns its guard only until the take is released or the route unmounts.
export function useTakeGuard(busy: boolean, held = false) {
  const phase = busy ? "busy" : held ? "held" : null;
  useLayoutEffect(() => {
    if (!phase) return;
    owners[phase]++;
    listeners.forEach(notify => notify());
    return () => {
      owners[phase]--;
      listeners.forEach(notify => notify());
    };
  }, [phase]);
}
