import { useLayoutEffect, useSyncExternalStore } from "react";

let owners = 0;
const listeners = new Set<() => void>();
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
};
export const hasTake = () => owners > 0;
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
