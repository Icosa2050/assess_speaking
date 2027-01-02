/**
 * Remembers a confirmed microphone test across launches.
 *
 * The pass is bound to the input device and the voice-processing setting it was
 * recorded with. Changing either one, losing the device, or a denied permission
 * invalidates it (see AppStoreProvider). Otherwise the learner is asked again
 * after MICROPHONE_CHECK_MAX_AGE_DAYS, which catches slow drift such as changed
 * system input gain, OS audio updates or a worn headset without asking for a
 * new sample on every launch.
 */
export const MICROPHONE_CHECK_MAX_AGE_DAYS = 30;
export const MICROPHONE_CHECK_STORAGE_KEY = "vostavo.microphone-check.v1";

const DAY_MS = 24 * 60 * 60 * 1000;
const MAX_AGE_MS = MICROPHONE_CHECK_MAX_AGE_DAYS * DAY_MS;
// Tolerate small clock corrections; a pass from the far future is not trusted.
const FUTURE_SKEW_MS = DAY_MS;

export interface MicrophoneCheck {
  deviceId: string;
  voiceProcessing: boolean;
  passedAt: number;
}

export const clearMicrophoneCheck = (): void => {
  try { window.localStorage.removeItem(MICROPHONE_CHECK_STORAGE_KEY); } catch { /* Storage may be disabled. */ }
};

export const persistMicrophoneCheck = (check: MicrophoneCheck): void => {
  try {
    window.localStorage.setItem(MICROPHONE_CHECK_STORAGE_KEY, JSON.stringify({ version: 1, ...check }));
  } catch { /* Keep the pass for this visit if storage is unavailable. */ }
};

const validTime = (time: unknown, now: number): time is number =>
  typeof time === "number" && Number.isFinite(time) && now - time <= MAX_AGE_MS && time - now <= FUTURE_SKEW_MS;

// An automatic signal check never stands in for a listener's confirmation.
const inlineKey = "vostavo.inline-microphone-check.v1";
interface InlineCheck extends MicrophoneCheck {
  selectedId: string;
  groupId: string;
}

// Group IDs identify hardware only within this document, even for the same device.
let inlineGroup: Pick<InlineCheck, "deviceId" | "passedAt" | "groupId"> | undefined;

export function bindInlineGroup(deviceId: string, passedAt: number, groupId: string) {
  inlineGroup = { deviceId, passedAt, groupId };
}

export function forgetInlineCheck() {
  inlineGroup = undefined;
  try { localStorage.removeItem(inlineKey); } catch { /* Storage is optional. */ }
}

export function rememberInlineCheck(check: InlineCheck) {
  if (!check.deviceId) return forgetInlineCheck();
  const { groupId, ...pass } = check;
  bindInlineGroup(pass.deviceId, pass.passedAt, groupId);
  try { localStorage.setItem(inlineKey, JSON.stringify({ version: 1, ...pass })); } catch { forgetInlineCheck(); }
}

export function readInlineCheck(selectedId: string, voiceProcessing: boolean): InlineCheck | undefined {
  try {
    const raw = localStorage.getItem(inlineKey);
    if (!raw) return;
    const value = JSON.parse(raw);
    if (value?.version === 1 && validTime(value.passedAt, Date.now()) &&
        value.selectedId === selectedId && value.voiceProcessing === voiceProcessing &&
        typeof value.deviceId === "string" && value.deviceId && value.deviceId.length <= 512) {
      const { deviceId, passedAt } = value;
      const groupId = inlineGroup && inlineGroup.deviceId === deviceId && inlineGroup.passedAt === passedAt
        ? inlineGroup.groupId : "";
      if (deviceId !== "default" || groupId) return { deviceId, passedAt, selectedId, voiceProcessing, groupId };
    }
  } catch { /* A missing or unreadable pass requires a check. */ }
  forgetInlineCheck();
}

/** Returns a still-valid remembered pass, discarding expired or malformed records. */
export const readMicrophoneCheck = (now = Date.now()): MicrophoneCheck | null => {
  let raw: string | null;
  try { raw = window.localStorage.getItem(MICROPHONE_CHECK_STORAGE_KEY); } catch { return null; }
  if (!raw) return null;
  try {
    const value = JSON.parse(raw) as Record<string, unknown> | null;
    if (value && value.version === 1 && typeof value.deviceId === "string" && value.deviceId.length <= 512 &&
      typeof value.voiceProcessing === "boolean" && validTime(value.passedAt, now)) {
      return { deviceId: value.deviceId, voiceProcessing: value.voiceProcessing, passedAt: value.passedAt };
    }
  } catch { /* Fall through and discard the unreadable record. */ }
  clearMicrophoneCheck();
  return null;
};

/**
 * The learner's own input and processing choice, kept across launches even
 * before a test passes, so a pick does not snap back to the default.
 */
export const MICROPHONE_CHOICE_STORAGE_KEY = "vostavo.microphone-choice.v1";

export interface MicrophoneChoice {
  deviceId: string;
  voiceProcessing: boolean;
  label?: string;
}

export const persistMicrophoneChoice = (choice: MicrophoneChoice): void => {
  try {
    const previous = readMicrophoneChoice();
    const label = choice.label ?? (previous?.deviceId === choice.deviceId ? previous.label : undefined);
    window.localStorage.setItem(MICROPHONE_CHOICE_STORAGE_KEY, JSON.stringify({ version: 1, ...choice, ...(label ? { label } : {}) }));
  } catch { /* Keep the choice for this visit if storage is unavailable. */ }
};

export const readMicrophoneChoice = (): MicrophoneChoice | null => {
  let raw: string | null;
  try { raw = window.localStorage.getItem(MICROPHONE_CHOICE_STORAGE_KEY); } catch { return null; }
  if (!raw) return null;
  try {
    const value = JSON.parse(raw) as Record<string, unknown> | null;
    if (value && value.version === 1 && typeof value.deviceId === "string" && value.deviceId.length <= 512 &&
      typeof value.voiceProcessing === "boolean") {
      return { deviceId: value.deviceId, voiceProcessing: value.voiceProcessing,
        ...(typeof value.label === "string" && value.label.length <= 256 ? { label: value.label } : {}) };
    }
  } catch { /* Fall through and discard the unreadable record. */ }
  try { window.localStorage.removeItem(MICROPHONE_CHOICE_STORAGE_KEY); } catch { /* Storage may be disabled. */ }
  return null;
};

/** Audio inputs, or undefined when the platform cannot enumerate them. */
export const listAudioInputs = async (): Promise<MediaDeviceInfo[] | undefined> => {
  try {
    const devices = await navigator.mediaDevices?.enumerateDevices?.();
    return devices?.filter(device => device.kind === "audioinput");
  } catch {
    return undefined;
  }
};

/** "" and Chromium's "default" follow the system default, which can move to another input. */
const followsSystemDefault = (deviceId: string): boolean => !deviceId || deviceId === "default";

/**
 * True when a specific remembered input is known to be gone. Without permission,
 * browsers hide device IDs; then nothing is known and the recorder reports a
 * missing device when it opens the stream.
 */
export const rememberedInputMissing = (deviceId: string, inputs: MediaDeviceInfo[] | undefined): boolean => {
  if (followsSystemDefault(deviceId) || !inputs) return false;
  // No inputs at all: the remembered one is certainly gone.
  if (inputs.length === 0) return true;
  const visible = inputs.map(input => input.deviceId).filter(Boolean);
  // A non-empty list with only blank IDs means IDs are hidden, not that the input is gone.
  return visible.length > 0 && !visible.includes(deviceId);
};

/** Whether a devicechange event means the tested input may no longer be the one in use. */
export const deviceChangeInvalidates = (deviceId: string, inputs: MediaDeviceInfo[] | undefined): boolean =>
  followsSystemDefault(deviceId) || !inputs || rememberedInputMissing(deviceId, inputs);
