import "@testing-library/jest-dom/vitest";
import { act, cleanup, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { apiClient } from "@/lib/api/client";
import type { SharingRoute } from "@/lib/api/types";
import * as navigation from "@/lib/navigation";
import { renderWithProviders } from "@/test/renderWithProviders";
import { SharingSummary, useSharingRoute } from "./sharing";
import { remember } from "./transcriptionChoice";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });
function Summary() {
  const { data } = useSharingRoute();
  return <SharingSummary route={data} locale="en" />;
}

it("keeps local sharing after Cancel download and replaces an online preview immediately", async () => {
  vi.spyOn(navigation, "INTERNAL_V5", "get").mockReturnValue(true);
  const local = { available: true, audio: { local: true }, analysis: { provider: "chatgpt_handoff" } } as SharingRoute;
  const read = vi.spyOn(apiClient, "getSharingRoute").mockResolvedValueOnce(local)
    .mockResolvedValueOnce({ available: false, reason: "online_unavailable" } as unknown as SharingRoute)
    .mockResolvedValueOnce(local);
  const { queryClient } = renderWithProviders(<Summary />);
  await screen.findByText(/Audio transcription stays/i);
  act(() => remember("defer"));
  expect(read).toHaveBeenCalledTimes(1);
  act(() => remember("online"));
  await screen.findByText(/Online transcription/i);
  act(() => remember("defer"));
  await screen.findByText(/Audio transcription stays/i);
  expect(queryClient.getQueriesData({ queryKey: ["runtime", "sharing"] })).toHaveLength(2);
  expect(read).toHaveBeenCalledTimes(3);
});
