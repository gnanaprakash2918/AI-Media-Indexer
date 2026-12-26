import { RequestError } from "../../api/client";

export function comparisonProblem(
  error: unknown,
  kind: "face" | "voice",
  automatic = false,
) {
  const model = kind === "face" ? "Face comparison" : "3D-Speaker";
  if (!(error instanceof RequestError))
    return automatic
      ? "Connection interrupted. Refresh to check whether your groups changed before retrying."
      : "Connection interrupted. Check that the local API is running.";
  switch (error.status) {
    case 401:
    case 403:
    case 404:
      return "This recording or track is no longer available for comparison. Refresh and check access.";
    case 409:
      return automatic && error.groupingIssue !== "playback"
        ? "Tracks changed or indexing is in progress. Check Jobs, then refresh and try grouping again."
        : "The playback copy changed or is unavailable. Check playback and refresh the recording.";
    case 422:
      return automatic
        ? "This API rejected the grouping request. Check the API version and refresh."
        : "Select a comparison window within the recording.";
    case 429:
      return "Another comparison is still running. Retry when it finishes.";
    case 502:
      return "The local API is unreachable. Check the server and retry.";
    case 503:
      if (error.groupingIssue === "invalid")
        return (
          model +
          " returned an invalid result. Restart the API and worker using RUN.md."
        );
      if (error.groupingIssue === "process")
        return (
          model +
          " stopped before finishing. Check the grouping error in the API log and verify the local model environment in RUN.md."
        );
      if (error.groupingIssue === "capacity")
        return "There are too many tracks to group at once. Use suggested matches in a shorter window.";
      return (
        model +
        " could not run. Check the local tracking models and Python environment in Settings."
      );
    case 504:
      return "The comparison timed out. Try a shorter window or start from a single clip.";
    default:
      return "The comparison failed in the API. If the app was updated, restart the API and refresh this page.";
  }
}

function waitForComparison(signal: AbortSignal, delay: number) {
  return new Promise<void>((resolve) => {
    const done = () => {
      window.clearTimeout(timer);
      signal.removeEventListener("abort", done);
      resolve();
    };
    const timer = window.setTimeout(done, delay);
    signal.addEventListener("abort", done, { once: true });
    if (signal.aborted) done();
  });
}

// The API rejects a busy comparison before any edit. Never replay a write
// after a timeout, a lost connection or any other uncertain outcome.
export async function withComparisonSlot<T>(
  signal: AbortSignal,
  waiting: (busy: boolean) => void,
  run: () => Promise<T>,
) {
  for (let attempt = 0; ; attempt++) {
    signal.throwIfAborted();
    try {
      return await run();
    } catch (error) {
      if (
        !(error instanceof RequestError) ||
        error.status !== 429 ||
        attempt >= 3
      )
        throw error;
      waiting(true);
      await waitForComparison(signal, 1000 * 2 ** attempt);
      if (!signal.aborted) waiting(false);
    }
  }
}
