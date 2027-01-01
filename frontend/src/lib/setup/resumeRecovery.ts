import { ApiClientError, apiClient } from "@/lib/api/client";

export function runningResumeJob(error: unknown): { jobId: string; routeLabel: string } | null {
  if (!(error instanceof ApiClientError) || error.code !== "resume_running" || !error.assessmentId) return null;
  return { jobId: error.assessmentId,
    routeLabel: [error.resumeProvider, error.resumeModel].filter(Boolean).join(" · ") };
}

export function uncertainResumeResponse(error: unknown): boolean {
  return error instanceof TypeError || error instanceof DOMException &&
    ["AbortError", "TimeoutError"].includes(error.name) ||
    error instanceof ApiClientError && (error.responseStatus === 408 || error.responseStatus >= 500);
}

async function acceptedRequest(request: Promise<Awaited<ReturnType<typeof apiClient.getAssessmentByRequest>>>) {
  try { return await request; }
  catch (error) {
    if (error instanceof ApiClientError && error.responseStatus === 404) return null;
    throw error;
  }
}

export async function findAcceptedResume(requestId: string, identity: {
  audioId: string; speakerId: string; sharingFingerprint: string;
}) {
  return acceptedRequest(apiClient.getAssessmentByRequest(requestId, identity));
}

export async function findAcceptedHistoryResume(sessionId: string, requestId: string, sharingFingerprint: string) {
  return acceptedRequest(apiClient.getHistoryResumeByRequest(sessionId, requestId, sharingFingerprint));
}
