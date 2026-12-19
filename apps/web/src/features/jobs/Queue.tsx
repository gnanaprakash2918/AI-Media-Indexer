import { useState, useEffect } from "react";
import { Link, useParams } from "react-router-dom";
import { post, type Client } from "../../api/client";
interface Job {
  id: string;
  revision: number;
  state: string;
  stage: string;
  attempts: number;
}
const controls: Record<string, string[]> = {
  paused: ["resume", "cancel"],
  ready: ["pause", "cancel"],
  running: ["pause", "cancel"],
  retry_wait: ["pause", "cancel"],
  failed: ["retry", "cancel"],
};
export function Queue({ api, root }: { api: Client; root: string }) {
  const { job } = useParams();
  const [tab, setTab] = useState("All");
  const sections: Record<string, string[]> = {
    Active: ["ready", "running", "retry_wait"],
    Paused: ["paused"],
    "Needs attention": ["failed"],
    Finished: ["committed", "cancelled"],
  };
  const [items, setItems] = useState<Job[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    let disposed = false;
    let timer: number;
    async function load() {
      try {
        const rows = job
          ? [await api<Job>("/jobs/" + job)]
          : (await api<{ items: Job[] }>("/jobs")).items;
        if (!disposed) {
          setItems(rows);
          setError("");
        }
      } catch {
        if (!disposed) setError("Job details unavailable");
      } finally {
        if (!disposed) timer = window.setTimeout(load, 1500);
      }
    }
    load();
    return () => {
      disposed = true;
      clearTimeout(timer);
    };
  }, [api, job, busy]);
  async function action(row: Job, name: string) {
    if (name === "cancel" && !confirm("Cancel this job?")) return;
    setBusy(true);
    try {
      await api(
        "/jobs/" + row.id + "/actions",
        post({ action: name, expected_revision: row.revision }),
      );
      setError("");
    } catch {
      setError("Job changed. Check its current state.");
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <div className="row">
        <h1>{job ? "Job details" : "Jobs"}</h1>
        {job && (
          <Link className="end accent" to={root + "/jobs"}>
            All jobs
          </Link>
        )}
      </div>
      {error && <p role="alert">{error}</p>}
      {!job && (
        <div className="row">
          {["All", ...Object.keys(sections)].map((name) => (
            <button
              key={name}
              aria-pressed={tab === name}
              onClick={() => setTab(name)}
            >
              {name}{" "}
              <span className="timecode">
                {name === "All"
                  ? items.length
                  : items.filter((item) => sections[name].includes(item.state))
                      .length}
              </span>
            </button>
          ))}
        </div>
      )}
      {items.length > 0 &&
        !job &&
        tab !== "All" &&
        !items.some((item) => sections[tab].includes(item.state)) && (
          <p>No jobs in this view</p>
        )}
      {items
        .filter(
          (row) => job || tab === "All" || sections[tab].includes(row.state),
        )
        .map((r) => (
          <section className="row job-entry" key={r.id}>
            <Link to={root + "/jobs/" + r.id}>{r.stage}</Link>
            <strong>{r.state}</strong>
            <small>Attempts {r.attempts}</small>
            {controls[r.state]?.map((name) => (
              <button
                key={name}
                disabled={busy}
                onClick={() => action(r, name)}
              >
                {name}
              </button>
            ))}
          </section>
        ))}
    </>
  );
}
