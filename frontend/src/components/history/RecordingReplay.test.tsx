import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { RecordingReplay } from "./RecordingReplay";

it("shows the retained audio length and repairs missing WebM duration metadata", () => {
  render(<RecordingReplay sessionId="take-1" label="Listen" unavailable="Unavailable" durationSeconds={35} />);
  expect(screen.getByText("35 s")).toBeVisible();
  const audio = document.querySelector("audio") as HTMLAudioElement;
  Object.defineProperty(audio, "duration", { configurable: true, value: 0 });
  fireEvent.loadedMetadata(audio);
  expect(audio.currentTime).toBe(1e10);
  fireEvent.seeked(audio);
  expect(audio.currentTime).toBe(0);
});
