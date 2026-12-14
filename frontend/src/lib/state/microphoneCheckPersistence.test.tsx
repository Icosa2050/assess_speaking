import { act, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  MICROPHONE_CHECK_MAX_AGE_DAYS,
  MICROPHONE_CHECK_STORAGE_KEY,
  MICROPHONE_CHOICE_STORAGE_KEY,
  persistMicrophoneCheck,
  persistMicrophoneChoice,
  readMicrophoneChoice,
} from "@/lib/setup/microphoneCheck";
import { AppStoreProvider, useAppStoreApi, type AppStoreApi } from "./appStore";

const DAY = 24 * 60 * 60 * 1000;
let api: AppStoreApi;
const Probe = () => { api = useAppStoreApi(); return null; };
const launch = async () => {
  const view = render(<AppStoreProvider><Probe /></AppStoreProvider>);
  await act(async () => { await Promise.resolve(); });
  return view;
};
const input = (deviceId: string) => ({ deviceId, kind: "audioinput" }) as MediaDeviceInfo;
const stored = () => window.localStorage.getItem(MICROPHONE_CHECK_STORAGE_KEY);
let inputs: MediaDeviceInfo[] = [];
let devices: EventTarget & { enumerateDevices: () => Promise<MediaDeviceInfo[]> };
let permission: EventTarget & { state: PermissionState };

beforeEach(() => {
  window.localStorage.clear();
  inputs = [input("usb-mic"), input("built-in")];
  devices = Object.assign(new EventTarget(), { enumerateDevices: vi.fn(async () => inputs) });
  permission = Object.assign(new EventTarget(), { state: "prompt" as PermissionState });
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: devices });
  Object.defineProperty(navigator, "permissions", { configurable: true, value: { query: vi.fn().mockResolvedValue(permission) } });
});
afterEach(() => {
  Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: undefined });
  Object.defineProperty(navigator, "permissions", { configurable: true, value: undefined });
});

describe("remembered microphone check", () => {
  it("restores a pass after relaunch with its device and processing setting", async () => {
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: false, passedAt: Date.now() - DAY });
    await launch();
    expect(api.getState()).toMatchObject({
      microphoneSetupPassed: true, microphoneStatus: "ready", microphoneDeviceId: "usb-mic", microphoneVoiceProcessing: false,
    });
  });

  it("keeps the pass when the platform reports the permission as prompt again after relaunch", async () => {
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: true, passedAt: Date.now() });
    await launch();
    expect(api.getState().microphoneSetupPassed).toBe(true);
    act(() => { permission.state = "denied"; permission.dispatchEvent(new Event("change")); });
    expect(api.getState().microphoneSetupPassed).toBe(false);
    expect(stored()).toBeNull();
  });

  it(`asks again after ${MICROPHONE_CHECK_MAX_AGE_DAYS} days`, async () => {
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: true, passedAt: Date.now() - (MICROPHONE_CHECK_MAX_AGE_DAYS + 1) * DAY });
    await launch();
    expect(api.getState().microphoneSetupPassed).toBe(false);
    expect(api.getState().microphoneDeviceId).toBe("");
  });

  it.each([["another input remains", ["built-in"]], ["no input remains", []]])("falls back to the system default when the remembered input is gone at launch (%s)", async (_, remaining) => {
    inputs = remaining.map(input);
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: true, passedAt: Date.now() });
    await launch();
    expect(api.getState()).toMatchObject({ microphoneSetupPassed: false, microphoneStatus: "unknown", microphoneDeviceId: "" });
    expect(stored()).toBeNull();
  });

  it("persists a new confirmation and forgets it when device or processing changes", async () => {
    await launch();
    act(() => { api.getState().setMicrophoneDeviceId("usb-mic"); api.getState().setMicrophoneStatus("ready"); api.getState().setMicrophoneSetupPassed(true); });
    expect(JSON.parse(stored()!)).toMatchObject({ deviceId: "usb-mic", voiceProcessing: true });
    act(() => api.getState().setMicrophoneVoiceProcessing(false));
    expect(stored()).toBeNull();
  });

  it("keeps a pass for a connected input when other hardware changes, but not once it is unplugged", async () => {
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: true, passedAt: Date.now() });
    await launch();
    inputs = [input("usb-mic"), input("built-in"), input("headset")];
    await act(async () => { devices.dispatchEvent(new Event("devicechange")); await Promise.resolve(); });
    expect(api.getState().microphoneSetupPassed).toBe(true);
    inputs = [input("built-in"), input("headset")];
    await act(async () => { devices.dispatchEvent(new Event("devicechange")); await Promise.resolve(); });
    expect(api.getState().microphoneSetupPassed).toBe(false);
    expect(stored()).toBeNull();
  });

  it("ignores a launch lookup that resolves after a reconnect was already checked", async () => {
    const pending: ((inputs: MediaDeviceInfo[]) => void)[] = [];
    devices.enumerateDevices = vi.fn(() => new Promise<MediaDeviceInfo[]>(resolve => { pending.push(resolve); }));
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: true, passedAt: Date.now() });
    await launch();
    expect(pending).toHaveLength(1);
    act(() => { devices.dispatchEvent(new Event("devicechange")); });
    await act(async () => { pending[1]([input("usb-mic")]); await Promise.resolve(); });
    await act(async () => { pending[0]([input("built-in")]); await Promise.resolve(); });
    expect(api.getState()).toMatchObject({ microphoneSetupPassed: true, microphoneDeviceId: "usb-mic" });
  });
});

describe("remembered microphone choice", () => {
  it("keeps the selected device label when processing changes before a test", async () => {
    persistMicrophoneChoice({ deviceId: "usb-mic", voiceProcessing: true, label: "Studio Display XDR Microphone" });
    await launch();
    act(() => api.getState().setMicrophoneVoiceProcessing(false));
    expect(readMicrophoneChoice()).toEqual({ deviceId: "usb-mic", voiceProcessing: false, label: "Studio Display XDR Microphone" });
  });

  it("keeps the learner's pick across a relaunch before any test passes", async () => {
    const first = await launch();
    act(() => { api.getState().setMicrophoneDeviceId("usb-mic"); api.getState().setMicrophoneVoiceProcessing(false); });
    expect(readMicrophoneChoice()).toEqual({ deviceId: "usb-mic", voiceProcessing: false });
    first.unmount();
    await launch();
    expect(api.getState()).toMatchObject({ microphoneDeviceId: "usb-mic", microphoneVoiceProcessing: false, microphoneSetupPassed: false });
  });

  it("falls back to the system default when the remembered pick is gone", async () => {
    persistMicrophoneChoice({ deviceId: "unplugged-mic", voiceProcessing: true });
    await launch();
    await act(async () => { await Promise.resolve(); });
    expect(api.getState().microphoneDeviceId).toBe("");
    expect(readMicrophoneChoice()).toEqual({ deviceId: "", voiceProcessing: true });
  });

  it("prefers a remembered pass over an older choice and discards unreadable choices", async () => {
    persistMicrophoneChoice({ deviceId: "built-in", voiceProcessing: false });
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: true, passedAt: Date.now() });
    await launch();
    expect(api.getState()).toMatchObject({ microphoneDeviceId: "usb-mic", microphoneVoiceProcessing: true });
    window.localStorage.setItem(MICROPHONE_CHOICE_STORAGE_KEY, "{broken");
    expect(readMicrophoneChoice()).toBeNull();
    expect(window.localStorage.getItem(MICROPHONE_CHOICE_STORAGE_KEY)).toBeNull();
  });
});
