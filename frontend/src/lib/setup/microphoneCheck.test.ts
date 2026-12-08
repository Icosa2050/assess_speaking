import { beforeEach, describe, expect, it } from "vitest";

import {
  deviceChangeInvalidates,
  MICROPHONE_CHECK_MAX_AGE_DAYS,
  MICROPHONE_CHECK_STORAGE_KEY,
  persistMicrophoneCheck,
  readMicrophoneCheck,
  rememberedInputMissing,
} from "./microphoneCheck";

const DAY = 24 * 60 * 60 * 1000;
const now = Date.UTC(2026, 11, 7);
const input = (deviceId: string) => ({ deviceId, kind: "audioinput" }) as MediaDeviceInfo;

beforeEach(() => window.localStorage.clear());

describe("remembered microphone check", () => {
  it("round-trips the device and processing setting the pass was recorded with", () => {
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: false, passedAt: now });
    expect(readMicrophoneCheck(now + DAY)).toEqual({ deviceId: "usb-mic", voiceProcessing: false, passedAt: now });
  });

  it(`asks again after ${MICROPHONE_CHECK_MAX_AGE_DAYS} days and discards the stale record`, () => {
    persistMicrophoneCheck({ deviceId: "usb-mic", voiceProcessing: true, passedAt: now });
    expect(readMicrophoneCheck(now + MICROPHONE_CHECK_MAX_AGE_DAYS * DAY)).not.toBeNull();
    expect(readMicrophoneCheck(now + MICROPHONE_CHECK_MAX_AGE_DAYS * DAY + 1)).toBeNull();
    expect(window.localStorage.getItem(MICROPHONE_CHECK_STORAGE_KEY)).toBeNull();
  });

  it.each([
    ["malformed JSON", "{"],
    ["wrong version", JSON.stringify({ version: 2, deviceId: "", voiceProcessing: true, passedAt: now })],
    ["missing setting", JSON.stringify({ version: 1, deviceId: "", passedAt: now })],
    ["future timestamp", JSON.stringify({ version: 1, deviceId: "", voiceProcessing: true, passedAt: now + 2 * DAY })],
  ])("ignores a %s record", (_, raw) => {
    window.localStorage.setItem(MICROPHONE_CHECK_STORAGE_KEY, raw);
    expect(readMicrophoneCheck(now)).toBeNull();
    expect(window.localStorage.getItem(MICROPHONE_CHECK_STORAGE_KEY)).toBeNull();
  });
});

describe("device changes", () => {
  it("keeps a specific input that is still connected", () => {
    expect(deviceChangeInvalidates("usb-mic", [input("built-in"), input("usb-mic")])).toBe(false);
    expect(rememberedInputMissing("usb-mic", [input("built-in"), input("usb-mic")])).toBe(false);
  });

  it("invalidates when the specific input is disconnected", () => {
    expect(deviceChangeInvalidates("usb-mic", [input("built-in")])).toBe(true);
    expect(rememberedInputMissing("usb-mic", [input("built-in")])).toBe(true);
  });

  it("invalidates when the only input is disconnected and none remain", () => {
    expect(rememberedInputMissing("usb-mic", [])).toBe(true);
    expect(deviceChangeInvalidates("usb-mic", [])).toBe(true);
  });

  it("invalidates the system default on any change because it may point elsewhere", () => {
    expect(deviceChangeInvalidates("", [input("built-in")])).toBe(true);
    expect(deviceChangeInvalidates("default", [input("default"), input("built-in")])).toBe(true);
    expect(rememberedInputMissing("", [input("built-in")])).toBe(false);
  });

  it("cannot judge hidden device IDs at launch but stays conservative on change", () => {
    expect(rememberedInputMissing("usb-mic", [input("")])).toBe(false);
    expect(rememberedInputMissing("usb-mic", undefined)).toBe(false);
    expect(deviceChangeInvalidates("usb-mic", undefined)).toBe(true);
  });
});
