import "@testing-library/jest-dom/vitest";
import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import { t } from "@/lib/i18n";
import { WhisperDownloadProgress } from "./WhisperDownloadProgress";

const translate = (key: string, vars?: Record<string, string | number>) => t(key, { locale: "en", vars });

it("shows transferred bytes instead of a rounded zero percent during a download", () => {
  render(<WhisperDownloadProgress view={{
    phase: "downloading", percent: 0, downloadedBytes: 3_000_000, totalBytes: 1_000_000_000,
    startedAt: new Date(Date.now() - 10_000).toISOString(), errorDetail: "", errorCode: "",
  }} translate={translate} locale="en" />);

  expect(screen.getByRole("progressbar")).not.toHaveAttribute("value");
  expect(screen.getByText(/Downloading speech model… 3 MB transferred; \d+s elapsed/)).toBeVisible();
  expect(screen.queryByText(/0%/)).not.toBeInTheDocument();
});

it("shows elapsed time when Xet has not reported any bytes", () => {
  render(<WhisperDownloadProgress view={{
    phase: "downloading", percent: 0, downloadedBytes: 0, totalBytes: 1_000_000_000,
    startedAt: new Date(Date.now() - 10_000).toISOString(), errorDetail: "", errorCode: "",
  }} translate={translate} locale="en" />);

  expect(screen.getByRole("progressbar")).not.toHaveAttribute("value");
  expect(screen.getByText(/Downloading speech model… \d+s elapsed/)).toBeVisible();
});
