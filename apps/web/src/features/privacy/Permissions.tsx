import { useEffect, useState } from "react";
import { post, type Client } from "../../api/client";
interface Status {
  bound: boolean;
  withdrawn: boolean;
  projection_purge?: string | null;
}
export function Permissions({
  api,
  invalidate,
  reviewer,
}: {
  api: Client;
  reviewer: boolean;
  invalidate: () => void;
}) {
  const [history, show] =
    useState<{ id: string; time: string; action: string }[]>();
  async function activity() {
    setError("");
    try {
      show(
        (
          await api<{ items: { id: string; time: string; action: string }[] }>(
            "/audit-logs",
          )
        ).items,
      );
    } catch {
      show(undefined);
      setError("Could not load export history.");
    }
  }
  const [state, setState] = useState<Status>();
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  useEffect(() => {
    api<Status>("/me/permissions")
      .then(setState)
      .catch(() => setError("Permission status unavailable"));
  }, [api]);
  async function withdraw() {
    if (
      !confirm(
        "Restrict this library pending review and withdraw all your permissions? This cannot be undone here.",
      )
    )
      return;
    setPending(true);
    try {
      await api("/withdrawals", post({}));
      invalidate();
    } catch {
      setError("Withdrawal could not be confirmed. Retry.");
      setPending(false);
    }
  }
  return (
    <>
      <h1>Privacy</h1>
      <section className="panel card">
        <h2>Personal search unavailable</h2>
        <p>
          Identity, cross-recording links, private diaries, external processing
          and export of personal media are disabled in this profile.
        </p>
        {state?.bound &&
          (state.withdrawn ? (
            <p>
              Restricted ·{" "}
              {state.projection_purge === "complete"
                ? "Local search projection cleanup complete. Other stores require separate review."
                : state.projection_purge === "needs_review"
                  ? "Cleanup needs operator review."
                  : "Purge pending"}
            </p>
          ) : (
            <button disabled={pending} onClick={withdraw}>
              Withdraw participation
            </button>
          ))}
        {error && <p role="alert">{error}</p>}
      </section>
      {reviewer && (
        <section className="panel card">
          <h2>Export activity</h2>
          <p>
            Review your 30 most recent previews and downloads for this library.
            The activity log omits transcript text.
          </p>
          <button onClick={activity}>
            {history ? "Refresh history" : "View export history"}
          </button>
          {history &&
            (history.length ? (
              <ol>
                {history.map((row) => (
                  <li key={row.id}>
                    {row.action.startsWith("region.")
                      ? "Silent clip"
                      : row.action.startsWith("insights.")
                        ? "Video insights"
                        : "Transcript"}{" "}
                    ·{" "}
                    {row.action.endsWith(".preview")
                      ? "Preview created"
                      : "Download approved"}{" "}
                    ·{" "}
                    <time dateTime={row.time}>
                      {new Date(row.time).toLocaleString()}
                    </time>
                  </li>
                ))}
              </ol>
            ) : (
              <p>No recent exports.</p>
            ))}
        </section>
      )}
    </>
  );
}
