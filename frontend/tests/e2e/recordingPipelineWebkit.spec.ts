import { stubReadyReadiness } from "../readinessStub";
import { backend, injectDraftBridge } from "../draftRecoveryFixture";
import { expect, test } from "../fixtures";

test.use({ browserName: "webkit", launchOptions: {} });

test("WebKit warns on silence, then bounds a long synthetic take", async ({ page }) => {
  test.setTimeout(120_000);
  await page.clock.install();
  await page.addInitScript(() => {
    localStorage.setItem("vostavo.microphone-check.v1", JSON.stringify({
      version: 1, deviceId: "", voiceProcessing: true, passedAt: Date.now(),
    }));
    let captureNumber = 0;
    const createAnalyser = AudioContext.prototype.createAnalyser;
    AudioContext.prototype.createAnalyser = function () {
      const analyser = createAnalyser.call(this);
      analyser.getFloatTimeDomainData = samples => samples.fill(captureNumber === 1 ? 0 : 0.02);
      return analyser;
    };
    const rate = 8_000;
    const count = rate * 12;
    const wave = (silent: boolean) => {
      const bytes = new ArrayBuffer(44 + count * 2);
      const view = new DataView(bytes);
      const label = (offset: number, value: string) => {
        for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
      };
      label(0, "RIFF"); view.setUint32(4, 0xffffffff, true);
      label(8, "WAVEfmt "); view.setUint32(16, 16, true);
      view.setUint16(20, 1, true); view.setUint16(22, 1, true);
      view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
      view.setUint16(32, 2, true); view.setUint16(34, 16, true);
      label(36, "data"); view.setUint32(40, 0xffffffff, true);
      if (!silent) for (let i = 0; i < count; i++) {
        view.setInt16(44 + i * 2, Math.round(5000 * Math.sin(2 * Math.PI * 440 * i / rate)), true);
      }
      return new Uint8Array(bytes);
    };
    Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
      static isTypeSupported() { return false; }
      state = "inactive"; mimeType = "audio/wav";
      ondataavailable: ((event: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null;
      startedAt = 0;
      emittedSamples = 0;
      interval = 0;
      bytes = wave(captureNumber === 1);
      emit() {
        const end = Math.min(count, Math.floor((performance.now() - this.startedAt) * rate / 1_000));
        if (end <= this.emittedSamples) return;
        const from = this.emittedSamples === 0 ? 0 : 44 + this.emittedSamples * 2;
        this.ondataavailable?.({ data: new Blob([this.bytes.slice(from, 44 + end * 2)]) });
        this.emittedSamples = end;
      }
      start() { this.state = "recording"; this.startedAt = performance.now(); this.interval = window.setInterval(() => this.emit(), 500); }
      requestData() { this.emit(); }
      stop() { this.state = "inactive"; window.clearInterval(this.interval); this.emit(); this.onstop?.(); }
    } });
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
      getUserMedia: async () => {
        captureNumber += 1;
        (window as Window & { safetyCaptureCount?: number }).safetyCaptureCount = captureNumber;
        const context = new AudioContext();
        const oscillator = context.createOscillator();
        oscillator.frequency.value = 440;
        const gain = context.createGain();
        gain.gain.value = captureNumber === 1 ? 0 : 0.1;
        const output = context.createMediaStreamDestination();
        oscillator.connect(gain); gain.connect(output);
        oscillator.start();
        await context.resume();
        const track = output.stream.getAudioTracks()[0];
        const stop = track.stop.bind(track);
        track.stop = () => { stop(); oscillator.stop(); void context.close(); };
        return output.stream;
      },
      enumerateDevices: async () => [], addEventListener: () => undefined, removeEventListener: () => undefined,
    } });
  });
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  await page.goto("/session-setup");
  await page.getByTestId("setup.speaker_id").fill("WebKit safety limits");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.record_start").click();
  await expect(page.getByTestId("speak.recording_status")).toContainText("Speak now", { timeout: 12_000 });
  expect(await page.evaluate(() => (window as Window & { safetyCaptureCount?: number }).safetyCaptureCount)).toBe(1);
  await page.clock.runFor(32_000);
  await expect(page.getByTestId("speak.silence_warning")).toContainText("Still there?");
  await page.clock.runFor(5_500);
  await expect(page.getByTestId("speak.recording_status")).toContainText("We didn't hear anything");
  await expect(page.locator("audio[src]")).toHaveCount(0);
  await page.getByTestId("speak.try_again").click();
  await expect(page.getByTestId("speak.recording_timer")).toHaveAttribute("data-recording", "true", { timeout: 12_000 });
  expect(await page.evaluate(() => (window as Window & { safetyCaptureCount?: number }).safetyCaptureCount)).toBe(2);
  await page.clock.runFor(1_000);
  const secondNow = await page.evaluate(() => Date.now());
  await page.clock.setFixedTime(new Date(secondNow + 300_500));
  await expect(page.getByTestId("speak.recording_status")).toContainText("5-minute limit", { timeout: 12_000 });
  await expect(page.locator("audio[src]")).toBeVisible();
});

test("WebKit captures a five-second sample and waits for teardown before Play", async ({ page }) => {
  await stubReadyReadiness(page);
  await page.addInitScript(() => {
    const sample = () => {
      const rate = 8000;
      const count = rate * 5;
      const bytes = new ArrayBuffer(44 + count * 2);
      const view = new DataView(bytes);
      const write = (offset: number, value: string) => {
        for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
      };
      write(0, "RIFF"); view.setUint32(4, bytes.byteLength - 8, true);
      write(8, "WAVEfmt "); view.setUint32(16, 16, true);
      view.setUint16(20, 1, true); view.setUint16(22, 1, true);
      view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
      view.setUint16(32, 2, true); view.setUint16(34, 16, true);
      write(36, "data"); view.setUint32(40, count * 2, true);
      for (let i = 0; i < count; i++) {
        view.setInt16(44 + i * 2, Math.round(3200 * Math.sin(2 * Math.PI * 440 * i / rate)), true);
      }
      return new Blob([bytes], { type: "audio/wav" });
    };
    // Linux WebKit can omit MediaRecorder even though its audio graph works.
    // The test supplies encoded PCM so it can still exercise the real meter,
    // five-second window, decoding, and playback handoff.
    Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
      static isTypeSupported() { return false; }
      state = "inactive";
      mimeType = "audio/wav";
      ondataavailable: ((event: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null;
      onerror: (() => void) | null = null;
      start() { this.state = "recording"; }
      stop() {
        this.state = "inactive";
        this.ondataavailable?.({ data: sample() });
        this.onstop?.();
      }
    } });
    const syntheticGetUserMedia = async () => {
      const context = new AudioContext();
      const oscillator = context.createOscillator();
      oscillator.frequency.value = 440;
      const gain = context.createGain();
      gain.gain.value = 0.1;
      const output = context.createMediaStreamDestination();
      oscillator.connect(gain); gain.connect(output);
      let started = false;
      window.setTimeout(() => { oscillator.start(); started = true; }, 3_000);
      await context.resume();
      const track = output.stream.getAudioTracks()[0];
      const stop = track.stop.bind(track);
      track.stop = () => { stop(); if (started) oscillator.stop(); void context.close(); };
      return output.stream;
    };
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
      getUserMedia: syntheticGetUserMedia,
      enumerateDevices: async () => [],
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    } });
  });
  await page.goto("/runtime-setup");
  await page.getByTestId("microphone-processing").uncheck();
  await page.getByTestId("microphone-test-start").click();
  await expect(page.getByTestId("microphone-test-status")).toContainText("Connecting the microphone");
  await expect(page.getByTestId("microphone-test-countdown")).toHaveCount(0);
  await expect(page.getByTestId("microphone-test-countdown")).toContainText("s left", { timeout: 10_000 });
  await expect(page.locator("#microphone-input-level")).not.toHaveAttribute("value", "0");
  await expect(page.getByTestId("microphone-test-status")).toContainText("Listen to the sample", { timeout: 15_000 });
  const playback = page.getByTestId("microphone-test-playback");
  await expect(playback).not.toHaveAttribute("controls", "");
  await expect(playback).toHaveAttribute("controls", "", { timeout: 6_000 });
});

test("WebKit stops a live microphone whose recorder produces no bytes", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("vostavo.microphone-check.v1", JSON.stringify({
      version: 1, deviceId: "", voiceProcessing: true, passedAt: Date.now(),
    }));
    (window as Window & { recorderProbes?: number }).recorderProbes = 0;
    (window as Window & { captureStarts?: number }).captureStarts = 0;
    Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
      static isTypeSupported() { return false; }
      state = "inactive";
      mimeType = "audio/wav";
      onstop: (() => void) | null = null;
      start() {
        this.state = "recording";
        const captureState = window as Window & { captureStarts?: number };
        captureState.captureStarts = (captureState.captureStarts ?? 0) + 1;
      }
      requestData() {
        const probeState = window as Window & { recorderProbes?: number };
        probeState.recorderProbes = (probeState.recorderProbes ?? 0) + 1;
      }
      stop() { this.state = "inactive"; this.onstop?.(); }
    } });
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
      getUserMedia: async () => {
        const context = new AudioContext();
        const oscillator = context.createOscillator();
        oscillator.frequency.value = 440;
        const output = context.createMediaStreamDestination();
        oscillator.connect(output);
        oscillator.start();
        await context.resume();
        const track = output.stream.getAudioTracks()[0];
        const stop = track.stop.bind(track);
        track.stop = () => { stop(); oscillator.stop(); void context.close(); };
        return output.stream;
      },
      enumerateDevices: async () => [],
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    } });
  });
  await injectDraftBridge(page);
  await backend(page, { uploads: 0, assessments: 0 });
  await page.goto("/session-setup");
  await page.getByTestId("setup.speaker_id").fill("WebKit stalled recorder");
  await page.getByTestId("setup.learning_language").selectOption("it");
  await page.getByTestId("setup.recommended_start").click();
  await page.getByTestId("setup.continue").click();
  await page.getByTestId("speak.record_start").click();
  await expect(page.getByTestId("speak.record_stop")).toBeVisible();
  await expect(page.getByTestId("speak.recording_status")).toContainText("received no audio after reconnecting", { timeout: 16_000 });
  await expect(page.getByTestId("speak.recording_status")).toContainText("Turn voice processing off");
  expect(await page.evaluate(() => (window as Window & { recorderProbes?: number }).recorderProbes)).toBe(2);
  expect(await page.evaluate(() => (window as Window & { captureStarts?: number }).captureStarts)).toBe(2);
  await expect(page.getByTestId("speak.record_stop")).toHaveCount(0);
  await expect(page.getByTestId("speak.signal_warning")).toHaveCount(0);
  await expect(page.getByTestId("speak.download_recording")).toHaveCount(0);
});

for (const [name, warmupFrequency] of [["quiet warm-up", 0], ["spoken warm-up", 440], ["boundary warm-up", 440]] as const) {
  test(`WebKit cues after live encoded frames and excludes ${name} from the take`, async ({ page }) => {
    await page.addInitScript(({ warmupHz, boundary }: { warmupHz: number; boundary: boolean }) => {
      localStorage.setItem("vostavo.microphone-check.v1", JSON.stringify({
        version: 1, deviceId: "", voiceProcessing: true, passedAt: Date.now(),
      }));
      const rate = 8_000;
      const count = rate * 10;
      const bytes = new ArrayBuffer(44 + count * 2);
      const view = new DataView(bytes);
      const label = (offset: number, value: string) => {
        for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
      };
      // The stub emits PCM up to the actual Stop time. An open-ended WAV
      // header lets WebKit decode the chunks without guessing that time here.
      label(0, "RIFF"); view.setUint32(4, 0xffffffff, true);
      label(8, "WAVEfmt "); view.setUint32(16, 16, true);
      view.setUint16(20, 1, true); view.setUint16(22, 1, true);
      view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
      view.setUint16(32, 2, true); view.setUint16(34, 16, true);
      label(36, "data"); view.setUint32(40, 0xffffffff, true);
      for (let i = 0; i < count; i++) {
        const frequency = i < rate * (boundary ? 4 : 3) ? warmupHz : i >= rate * (boundary ? 4.2 : 4) ? 880 : 0;
        view.setInt16(44 + i * 2, Math.round(5000 * Math.sin(2 * Math.PI * frequency * i / rate)), true);
      }
      const wave = new Uint8Array(bytes);
      Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
        static isTypeSupported() { return false; }
        state = "inactive"; mimeType = "audio/wav";
        ondataavailable: ((event: { data: Blob }) => void) | null = null;
        onstop: (() => void) | null = null;
        startedAt = 0;
        emittedSamples = 0;
        emitThrough(seconds: number) {
          const end = Math.min(count, Math.floor(seconds * rate));
          if (end <= this.emittedSamples) return;
          const from = this.emittedSamples === 0 ? 0 : 44 + this.emittedSamples * 2;
          this.ondataavailable?.({ data: new Blob([wave.slice(from, 44 + end * 2)]) });
          this.emittedSamples = end;
        }
        start() {
          this.state = "recording";
          this.startedAt = performance.now();
          for (let second = 1; second <= 4; second++) {
            window.setTimeout(() => {
              if (this.state === "recording") this.emitThrough((performance.now() - this.startedAt) / 1_000);
            }, second * 1_000);
          }
        }
        requestData() { /* Regular chunks carry the warm-up proof. */ }
        stop() {
          this.state = "inactive";
          this.emitThrough((performance.now() - this.startedAt) / 1_000);
          this.onstop?.();
        }
      } });
      Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
        getUserMedia: async () => {
          const context = new AudioContext();
          const oscillator = context.createOscillator();
          oscillator.frequency.value = 880;
          const gain = context.createGain();
          gain.gain.value = 0;
          const output = context.createMediaStreamDestination();
          oscillator.connect(gain); gain.connect(output);
          oscillator.start();
          window.setTimeout(() => { gain.gain.value = 0.1; }, 4_200);
          await context.resume();
          const track = output.stream.getAudioTracks()[0];
          const stop = track.stop.bind(track);
          track.stop = () => { stop(); oscillator.stop(); void context.close(); };
          return output.stream;
        },
        enumerateDevices: async () => [], addEventListener: () => undefined, removeEventListener: () => undefined,
      } });
    }, { warmupHz: warmupFrequency, boundary: name === "boundary warm-up" });
    await injectDraftBridge(page);
    await backend(page, { uploads: 0, assessments: 0 });
    await page.goto("/session-setup");
    await page.getByTestId("setup.speaker_id").fill("WebKit cue trim");
    await page.getByTestId("setup.learning_language").selectOption("it");
    await page.getByTestId("setup.recommended_start").click();
    await page.getByTestId("setup.continue").click();
    await page.getByTestId("speak.record_start").click();
    await expect(page.getByTestId("speak.recording_status")).toContainText("Wait for Speak now");
    await page.waitForTimeout(3_500);
    await expect(page.getByTestId("speak.recording_status")).toContainText("Wait for Speak now");
    await expect(page.getByTestId("speak.recording_timer")).toHaveAttribute("data-recording", "true", { timeout: 4_000 });
    await expect(page.getByTestId("speak.recording_status")).not.toContainText("Wait for Speak now");
    // Expose delays between the cue and Stop, as on a loaded CI runner.
    await page.waitForTimeout(800);
    await page.waitForTimeout(2_000);
    await page.getByTestId("speak.record_stop").click();
    const player = page.locator("audio[src]");
    await expect(player).toBeVisible({ timeout: 10_000 });
    const saved = await player.evaluate(async audio => {
      const response = await fetch((audio as HTMLAudioElement).src);
      const file = await response.blob();
      const context = new OfflineAudioContext(1, 1, 16_000);
      const decoded = await context.decodeAudioData(await file.arrayBuffer());
      const samples = decoded.getChannelData(0);
      const rate = decoded.sampleRate;
      let firstHalfCrossings = 0;
      for (let i = 1; i < Math.min(samples.length, rate / 2); i++) {
        if (samples[i - 1] <= 0 && samples[i] > 0) firstHalfCrossings++;
      }
      const windowLength = Math.round(rate / 4);
      const tonePeak = (frequency: number) => {
        let peak = 0;
        for (let start = 0; start + windowLength <= samples.length; start += windowLength / 2) {
          let sine = 0, cosine = 0;
          for (let i = start; i < start + windowLength; i++) {
            const angle = 2 * Math.PI * frequency * i / rate;
            sine += samples[i] * Math.sin(angle);
            cosine += samples[i] * Math.cos(angle);
          }
          peak = Math.max(peak, Math.hypot(sine, cosine));
        }
        return peak;
      };
      return { type: file.type, duration: decoded.duration, firstHalfCrossings,
        warmupPeak: tonePeak(440), answerPeak: tonePeak(880) };
    });
    expect(saved.type).toBe("audio/wav");
    expect(saved.duration).toBeGreaterThan(1.7);
    expect(saved.duration).toBeLessThan(5.5); // Still rejects the untrimmed 6.8 s+ fixture despite cue polling lag.
    expect(saved.firstHalfCrossings).toBeGreaterThan(name === "boundary warm-up" ? 150 : 350);
    expect(saved.answerPeak).toBeGreaterThan(100);
    expect(saved.warmupPeak / saved.answerPeak).toBeLessThan(0.1); // No spoken warm-up anywhere in the take.
  });
}

test("WebKit restores the saved mic and level, then previews PCM without passing a broken recorder", async ({ page }) => {
  await stubReadyReadiness(page);
  await page.addInitScript(({ apiBaseUrl }: { apiBaseUrl: string }) => {
    localStorage.setItem("vostavo.microphone-choice.v1", JSON.stringify({
      version: 1, deviceId: "studio-mic", voiceProcessing: false, label: "Studio Display XDR Microphone",
    }));
    (window as Window & { __VOSTAVO_DESKTOP__?: unknown }).__VOSTAVO_DESKTOP__ = {
      apiBaseUrl, deploymentMode: "local", launchMode: "packaged",
      microphoneInputVolume: async () => ({ volume: 0.7, device: "Studio Display XDR Microphone" }),
    };
    Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
      static isTypeSupported() { return true; }
      state = "inactive"; mimeType = "audio/webm";
      ondataavailable: ((event: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null;
      start() { this.state = "recording"; window.setTimeout(() => this.ondataavailable?.({ data: new Blob(["invalid webm frame"]) }), 100); }
      stop() { this.state = "inactive"; this.ondataavailable?.({ data: new Blob(["invalid webm end"]) }); this.onstop?.(); }
    } });
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
      enumerateDevices: async () => [{ kind: "audioinput", deviceId: "", label: "" }],
      addEventListener: () => undefined, removeEventListener: () => undefined,
      getUserMedia: async () => {
        const context = new AudioContext();
        const oscillator = context.createOscillator(); oscillator.frequency.value = 440;
        const gain = context.createGain(); gain.gain.value = 0.1;
        const output = context.createMediaStreamDestination();
        oscillator.connect(gain); gain.connect(output); oscillator.start();
        await context.resume();
        const track = output.stream.getAudioTracks()[0];
        const stop = track.stop.bind(track);
        track.stop = () => { stop(); oscillator.stop(); void context.close(); };
        return output.stream;
      },
    } });
  }, { apiBaseUrl: process.env.VOSTAVO_FIXTURE_BACKEND_URL || "http://127.0.0.1:8800" });
  await page.goto("/runtime-setup");
  await expect(page.getByTestId("microphone-device")).toHaveValue("studio-mic");
  await expect(page.getByTestId("microphone-device")).toContainText("Studio Display XDR Microphone");
  await expect(page.getByTestId("microphone-input-volume")).toHaveValue("70");
  await page.getByTestId("microphone-test-start").click();
  await expect(page.getByTestId("microphone-test-status")).toContainText("Turn on Voice processing", { timeout: 15_000 });
  await expect(page.getByTestId("microphone-enable-processing")).toBeVisible();
  await expect(page.getByTestId("microphone-test-confirm")).toHaveCount(0);
  const playback = page.getByTestId("microphone-test-playback");
  await expect(playback).toBeVisible();
  const sample = await playback.evaluate(async element => {
    const blob = await fetch((element as HTMLAudioElement).src).then(response => response.blob());
    const context = new OfflineAudioContext(1, 1, 16_000);
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    return { type: blob.type, duration: decoded.duration };
  });
  expect(sample.type).toBe("audio/wav");
  expect(sample.duration).toBeGreaterThanOrEqual(4.5);
});

test("WebKit keeps a generic VP-off opening failure on the ordinary retry path", async ({ page }) => {
  await stubReadyReadiness(page);
  await page.addInitScript(() => {
    // Linux WebKit may omit MediaRecorder entirely. Supply the API so this
    // case reaches the injected opening error instead of "unsupported".
    Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {} });
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
      getUserMedia: async () => { throw new DOMException("Capture could not start", "AbortError"); },
      enumerateDevices: async () => [],
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    } });
  });
  await page.goto("/runtime-setup");
  await page.getByTestId("microphone-processing").uncheck();
  await page.getByTestId("microphone-test-start").click();
  await expect(page.getByTestId("microphone-test-status")).toContainText("The microphone test failed. Check your input device and try again.");
  await expect(page.getByTestId("microphone-enable-processing")).toHaveCount(0);
  await expect(page.getByTestId("microphone-test-start")).toHaveText("Try again");
});

test("WebKit explains a too-quiet sample and offers the level slider, Sound settings and Test again", async ({ page }) => {
  await stubReadyReadiness(page);
  await page.addInitScript(({ apiBaseUrl }) => {
    const calls = { read: [] as unknown[], write: [] as unknown[][], open: 0 };
    (window as Window & { levelCalls?: typeof calls }).levelCalls = calls;
    let volume = 0.4;
    // The Tauri CoreAudio commands are mocked; the slider must only write on a user move.
    (window as Window & { __VOSTAVO_DESKTOP__?: unknown }).__VOSTAVO_DESKTOP__ = {
      apiBaseUrl, deploymentMode: "local", launchMode: "packaged",
      microphoneInputVolume: async (label: string | null) => { calls.read.push(label); return { volume, device: "MacBook Pro Microphone" }; },
      setMicrophoneInputVolume: async (label: string | null, next: number) => { calls.write.push([label, next]); volume = next; return { volume, device: "MacBook Pro Microphone" }; },
      openSoundInputSettings: async () => { calls.open += 1; },
    };
    const sample = () => {
      const rate = 8000; const count = rate * 7;
      const bytes = new ArrayBuffer(44 + count * 2); const view = new DataView(bytes);
      const write = (offset: number, value: string) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
      write(0, "RIFF"); view.setUint32(4, bytes.byteLength - 8, true); write(8, "WAVEfmt "); view.setUint32(16, 16, true);
      view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
      view.setUint16(32, 2, true); view.setUint16(34, 16, true); write(36, "data"); view.setUint32(40, count * 2, true);
      for (let i = 0; i < count; i++) view.setInt16(44 + i * 2, Math.round(60 * Math.sin(2 * Math.PI * 440 * i / rate)), true);
      return new Blob([bytes], { type: "audio/wav" });
    };
    Object.defineProperty(window, "MediaRecorder", { configurable: true, value: class {
      static isTypeSupported() { return false; }
      state = "inactive"; mimeType = "audio/wav";
      ondataavailable: ((event: { data: Blob }) => void) | null = null;
      onstop: (() => void) | null = null; onerror: (() => void) | null = null;
      start() { this.state = "recording"; }
      stop() { this.state = "inactive"; this.ondataavailable?.({ data: sample() }); this.onstop?.(); }
    } });
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
      // A faint but present voice: above the signal floor, below speech level.
      getUserMedia: async () => {
        const context = new AudioContext();
        const oscillator = context.createOscillator(); oscillator.frequency.value = 440;
        const gain = context.createGain(); gain.gain.value = 0.003;
        const output = context.createMediaStreamDestination();
        oscillator.connect(gain); gain.connect(output); oscillator.start();
        await context.resume();
        const track = output.stream.getAudioTracks()[0];
        const stop = track.stop.bind(track);
        track.stop = () => { stop(); oscillator.stop(); void context.close(); };
        return output.stream;
      },
      enumerateDevices: async () => [],
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    } });
  }, { apiBaseUrl: process.env.VOSTAVO_FIXTURE_BACKEND_URL || "http://127.0.0.1:8800" });
  await page.goto("/runtime-setup");
  const slider = page.getByTestId("microphone-input-volume");
  await expect(slider).toHaveValue("40");
  await expect(page.getByTestId("microphone-input-volume-value")).toHaveText("40%");
  await expect(page.getByTestId("microphone-processing")).toBeChecked();
  await page.getByTestId("microphone-test-start").click();
  await expect(page.getByTestId("microphone-test-countdown")).toContainText("s left", { timeout: 10_000 });
  const status = page.getByTestId("microphone-test-status");
  await expect(status).toContainText("Your microphone is too quiet", { timeout: 15_000 });
  await expect(status).toContainText("Move the Microphone level slider up");
  await expect(page.getByTestId("microphone-open-sound-settings")).toHaveText("Open Sound settings");
  await expect(page.getByTestId("microphone-test-start")).toHaveText("Test again");
  await expect(page.locator("#microphone-input-level")).toBeVisible();
  const calls = () => page.evaluate(() => (window as Window & { levelCalls?: { read: unknown[]; write: unknown[][]; open: number } }).levelCalls!);
  expect((await calls()).write).toEqual([]);
  await page.getByTestId("microphone-open-sound-settings").click();
  expect((await calls()).open).toBe(1);
  await slider.fill("70");
  await expect(page.getByTestId("microphone-input-volume-value")).toHaveText("70%");
  expect((await calls()).write).toEqual([[null, 0.7]]);
  // The quiet sample belonged to the old level and is discarded.
  await expect(page.getByTestId("microphone-test-playback")).toHaveCount(0);
  await expect(status).not.toContainText("too quiet");
});
