/** AppKit updates this before dispatching vostavo:occlusionchange. */
type OcclusionWindow = Window & { __VOSTAVO_OCCLUDED__?: boolean };

export const windowIsCovered = (): boolean =>
  document.visibilityState === "hidden" || (window as OcclusionWindow).__VOSTAVO_OCCLUDED__ === true;

/** Count only time in which WebKit can answer a microphone request. */
export const visibleDeadline = (milliseconds: number, onCovered: (covered: boolean) => void, paused = false) => {
  let remaining = milliseconds;
  let startedAt = 0;
  let timer: number | undefined;
  let disposed = false;
  let rejectTimeout!: (reason: Error) => void;
  const timeout = new Promise<never>((_, reject) => { rejectTimeout = reject; });
  const update = () => {
    if (disposed) return;
    if (timer !== undefined) {
      window.clearTimeout(timer);
      timer = undefined;
      remaining -= Date.now() - startedAt;
    }
    const covered = windowIsCovered();
    onCovered(covered);
    if (!covered && !paused) {
      startedAt = Date.now();
      timer = window.setTimeout(() => {
        timer = undefined;
        const error = new Error("Microphone request did not resolve.");
        error.name = "TimeoutError";
        rejectTimeout(error);
      }, Math.max(0, remaining));
    }
  };
  document.addEventListener("visibilitychange", update);
  window.addEventListener("vostavo:occlusionchange", update);
  update();
  return {
    timeout,
    resume: () => { if (paused) { paused = false; update(); } },
    dispose: () => {
      disposed = true;
      if (timer !== undefined) window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", update);
      window.removeEventListener("vostavo:occlusionchange", update);
    },
  };
};
