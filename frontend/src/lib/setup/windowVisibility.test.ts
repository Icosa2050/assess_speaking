import { afterEach, expect, it, vi } from "vitest";
import { visibleDeadline, windowIsCovered } from "./windowVisibility";

const descriptor = Object.getOwnPropertyDescriptor(document, "visibilityState");
afterEach(() => {
  if (descriptor) Object.defineProperty(document, "visibilityState", descriptor);
  delete (window as Window & { __VOSTAVO_OCCLUDED__?: boolean }).__VOSTAVO_OCCLUDED__;
  vi.useRealTimers();
});

it("pauses the deadline on document visibilitychange and resumes with its remaining time", async () => {
  vi.useFakeTimers();
  const states: boolean[] = [];
  const deadline = visibleDeadline(1_000, covered => states.push(covered));
  const timedOut = vi.fn();
  void deadline.timeout.catch(timedOut);
  await vi.advanceTimersByTimeAsync(400);
  Object.defineProperty(document, "visibilityState", { configurable: true, value: "hidden" });
  document.dispatchEvent(new Event("visibilitychange"));
  expect(windowIsCovered()).toBe(true);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(timedOut).not.toHaveBeenCalled();
  Object.defineProperty(document, "visibilityState", { configurable: true, value: "visible" });
  document.dispatchEvent(new Event("visibilitychange"));
  await vi.advanceTimersByTimeAsync(599);
  expect(timedOut).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(1);
  expect(timedOut).toHaveBeenCalledOnce();
  expect(states).toEqual([false, true, false]);
  deadline.dispose();
});

it("does not start its clock while the page is already hidden", async () => {
  vi.useFakeTimers();
  Object.defineProperty(document, "visibilityState", { configurable: true, value: "hidden" });
  const states: boolean[] = [];
  const deadline = visibleDeadline(1_000, covered => states.push(covered));
  const timedOut = vi.fn();
  void deadline.timeout.catch(timedOut);
  await vi.advanceTimersByTimeAsync(5_000);
  expect(timedOut).not.toHaveBeenCalled();
  Object.defineProperty(document, "visibilityState", { configurable: true, value: "visible" });
  document.dispatchEvent(new Event("visibilitychange"));
  await vi.advanceTimersByTimeAsync(1_000);
  expect(timedOut).toHaveBeenCalledOnce();
  expect(states).toEqual([true, false]);
  deadline.dispose();
});
