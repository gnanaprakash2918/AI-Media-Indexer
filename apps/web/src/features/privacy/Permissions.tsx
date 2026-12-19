import { useEffect, useState } from "react";
import { post, type Client } from "../../api/client";
interface Status {
  bound: boolean;
  withdrawn: boolean;
}
export function Permissions({
  api,
  invalidate,
}: {
  api: Client;
  invalidate: () => void;
}) {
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
          and export are disabled in this profile.
        </p>
        {state?.bound &&
          (state.withdrawn ? (
            <p>Restricted · Purge pending</p>
          ) : (
            <button disabled={pending} onClick={withdraw}>
              Withdraw participation
            </button>
          ))}
        {error && <p role="alert">{error}</p>}
      </section>
    </>
  );
}
