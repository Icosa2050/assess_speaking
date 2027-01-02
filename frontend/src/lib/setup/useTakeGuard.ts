import { useLayoutEffect, useSyncExternalStore } from "react";

import type { FeedbackMode } from "@/lib/api/types";

// Install before BrowserRouter subscribes. At window's event target registration
// order matters, even with capture enabled. Only a live exercise owns Back.
export const recordingBack = { current: null as ((event: PopStateEvent) => void) | null };
export function useRecordingNavigation(enabled: boolean) {
  useLayoutEffect(() => {
    if (!enabled) return;
    const back = (event: PopStateEvent) => recordingBack.current?.(event);
    window.addEventListener("popstate", back, true);
    return () => window.removeEventListener("popstate", back, true);
  }, [enabled]);
}

const owners = { busy: 0, held: 0 };
const listeners = new Set<() => void>();
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
};
// Only live capture and approval hide navigation. Saving and analysis still guard the mode.
let focused = 0;
let liveRecorders = 0;
export const isRecording = () => liveRecorders > 0;
let preparing = 0;
export const hasCapturePriority = () => preparing > 0 || isRecording();
export const useCaptureActive = () => useSyncExternalStore(subscribe, hasCapturePriority);

// The check and countdown need the same resources as capture but keep the menu.
export function useCapturePriority(active: boolean) {
  useLayoutEffect(() => {
    if (!active) return;
    preparing++;
    listeners.forEach(notify => notify());
    return () => {
      preparing--;
      listeners.forEach(notify => notify());
    };
  }, [active]);
}
export const useMenuHidden = () => useSyncExternalStore(subscribe, () => focused > 0);
export function useHideMenu(active: boolean, reason: "recording" | "approval") {
  useLayoutEffect(() => {
    if (!active) return;
    focused++;
    if (reason === "recording") liveRecorders++;
    listeners.forEach(notify => notify());
    return () => {
      focused--;
      if (reason === "recording") liveRecorders--;
      listeners.forEach(notify => notify());
    };
  }, [active, reason]);
}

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
