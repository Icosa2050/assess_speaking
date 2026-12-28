import { QueryClient, replaceEqualDeep } from "@tanstack/react-query";

export const pollingIntervals = {
  liveMs: 1_500,
  assessmentMs: 4_000,
  backgroundMs: 15_000,
} as const;

export const queryKeys = {
  health: ["health"] as const,
  diagnostics: ["diagnostics"] as const,
  readiness: ["readiness"] as const,
  runtime: ["runtime"] as const,
  samples: ["samples"] as const,
  history: ["history"] as const,
  historyDetail: (sessionId: string) => ["history", "detail", sessionId] as const,
  assessment: (assessmentId: string) => ["assessments", assessmentId] as const,
  maintenanceStorage: ["maintenance", "storage"] as const,
} as const;

const shouldRetry = (failureCount: number, error: unknown): boolean => {
  if (failureCount >= 1) {
    return false;
  }

  if (
    typeof error === "object" &&
    error !== null &&
    "responseStatus" in error &&
    typeof error.responseStatus === "number" &&
    error.responseStatus >= 400 &&
    error.responseStatus < 500
  ) {
    return false;
  }

  return true;
};

export const createQueryClient = () => {
  const client = new QueryClient({
    defaultOptions: {
      // Browser connectivity says nothing about the local desktop backend.
      queries: {
        networkMode: "always",
        retry: shouldRetry,
        staleTime: 0,
        refetchOnWindowFocus: true,
      },
      mutations: {
        networkMode: "always",
        retry: false,
      },
    },
  });
  // An older settings read cannot undo a choice the backend already accepted.
  client.setQueryDefaults(["runtime", "settings"], {
    structuralSharing: (previous, next) => {
      const saved = previous as { acceptedChoice?: boolean; tutor_revision: number } | undefined;
      const incoming = next as { tutor_revision?: number } | undefined;
      return saved?.acceptedChoice && incoming?.tutor_revision !== undefined && incoming.tutor_revision < saved.tutor_revision
        ? previous : replaceEqualDeep(previous, next);
    },
  });
  return client;
};
