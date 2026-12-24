import { useEffect, useState } from "react";
import { Download, Check, LoaderCircle } from "lucide-react";
import { post, type Client } from "../../api/client";

type Model = {
  key: string;
  name: string;
  task: string;
  url: string | null;
  sources: string[];
  active: boolean;
  saved: boolean;
  selectable: boolean;
  present: boolean;
  bytes?: number | null;
  downloadable: boolean;
  manual: boolean;
  blocked: boolean;
};
type Action = "download" | "select";
type Catalog = {
  items: Model[];
  operation?: {
    key: string;
    action: Action;
    state: "running" | "complete" | "failed";
  } | null;
};

export function ModelManager({ api }: { api: Client }) {
  const [catalog, set] = useState<Catalog>();
  const [version, refresh] = useState(0);
  const [failed, fail] = useState(false);
  const [sending, send] = useState(false);
  const [selection, choose] = useState("");
  const [url, change] = useState("");
  const [accepted, accept] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    async function load() {
      try {
        const data = await api<Catalog>("/models", {
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        set(data);
        fail(false);
        if (data.operation?.state === "running")
          timer = window.setTimeout(load, 1500);
      } catch {
        if (!controller.signal.aborted) fail(true);
      }
    }
    void load();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [api, version]);
  if (failed)
    return (
      <p role="alert">
        Couldn’t refresh local model settings.{" "}
        <button onClick={() => refresh((v) => v + 1)}>Retry</button>
      </p>
    );
  if (!catalog) return <p role="status">Reading model files…</p>;
  const { items, operation } = catalog;
  const source = url.trim().replace(/\/$/, "");
  const model = source
    ? items.find((m) => m.url === source)
    : (items.find((m) => m.key === selection) ??
      items.find((m) => m.active) ??
      items[0]);
  const busy = sending || operation?.state === "running";
  const pending = items.filter((i) => i.saved && !i.active);
  const task = items.find((i) => i.key === operation?.key);
  async function apply(action: Action) {
    if (!model || busy) return;
    send(true);
    try {
      await api(
        "/models",
        post({
          action,
          key: model.key,
          source: source || null,
          accepted: action === "download" && accepted,
        }),
      );
      accept(false);
      set(
        (prev) =>
          prev && {
            ...prev,
            operation: { key: model.key, action, state: "running" },
          },
      );
      refresh((v) => v + 1);
    } catch {
      fail(true);
    } finally {
      send(false);
    }
  }
  return (
    <section className="model-manager" aria-label="Manage local models">
      <label>
        Model and task
        <select
          value={model?.key ?? ""}
          onChange={(e) => {
            choose(e.target.value);
            change("");
            accept(false);
          }}
          disabled={busy}
        >
          {!model && <option value="">Choose a supported model</option>}
          {Array.from(new Set(items.map((i) => i.task))).map((t) => (
            <optgroup label={t} key={t}>
              {items
                .filter((i) => i.task === t)
                .map((i) => (
                  <option key={i.key} value={i.key}>
                    {i.name}
                    {i.active
                      ? " · Current"
                      : i.saved
                        ? " · Saved"
                        : !i.present
                          ? " · Missing"
                          : ""}
                  </option>
                ))}
            </optgroup>
          ))}
        </select>
      </label>
      <label>
        Model URL
        <input
          type="url"
          value={url}
          disabled={busy}
          placeholder="Or paste a supported release URL"
          aria-invalid={!model}
          onChange={(e) => {
            change(e.target.value);
            accept(false);
          }}
        />
      </label>
      {!model ? (
        <small role="alert">
          Unrecognized model URL. Choose a supported release from the list.
        </small>
      ) : (
        <div className="model-choice">
          <strong>{model.task}</strong>
          <small>
            {model.active ? "Current selection. " : ""}
            {model.present
              ? model.sources.length
                ? "Files present. Checked before use."
                : "Uses built-in settings."
              : "Missing model files."}
          </small>
          {!!model.sources.length && (
            <details>
              <summary>Release sources and terms</summary>
              {model.sources.map((link) => {
                const project = link.startsWith(
                  "https://media.githubusercontent.com/",
                )
                  ? "https://github.com/opencv/opencv_zoo"
                  : link.split("/releases/download/")[0];
                return (
                  <div key={link}>
                    <a href={project} target="_blank" rel="noreferrer">
                      {project}
                    </a>
                    {project !== link && <small>{link}</small>}
                  </div>
                );
              })}
              <small>
                Only listed releases can be installed. Files are verified
                against the approved revision.
              </small>
            </details>
          )}
          {model.manual && (
            <small>
              ArcFace requires a separately authorized local buffalo_l
              installation. You can download the other dependencies here.
            </small>
          )}
          {model.downloadable && (
            <>
              <label className="model-terms">
                <input
                  type="checkbox"
                  checked={accepted}
                  disabled={busy}
                  onChange={(e) => accept(e.target.checked)}
                />{" "}
                I accept the model terms for these downloads.
              </label>
              <button
                className="primary"
                disabled={busy || !accepted}
                onClick={() => void apply("download")}
              >
                <Download size={16} /> Download weights
              </button>
              <small>
                {model.bytes
                  ? Math.ceil(model.bytes / 1e6) + " MB"
                  : "Downloads may be several GB"}
                . Install the runtime separately if required.
              </small>
            </>
          )}
          {model.blocked ? (
            <small>Selection is managed outside the local configuration.</small>
          ) : model.present && model.key.includes("/") && !model.selectable ? (
            <small>
              Compatible runtime or dependency unavailable. Check the local
              installation.
            </small>
          ) : (
            model.selectable &&
            !model.saved && (
              <>
                <small>
                  Saves this choice for all local libraries in .env. Existing
                  recordings stay unchanged.
                </small>
                <button disabled={busy} onClick={() => void apply("select")}>
                  <Check size={16} /> Use this model
                </button>
              </>
            )
          )}
        </div>
      )}
      <div role="status">
        {busy ? (
          <span className="row">
            <LoaderCircle size={17} />{" "}
            {operation?.action === "download"
              ? "Downloading and verifying"
              : "Checking files"}{" "}
            {task?.name}…
          </span>
        ) : operation?.state === "failed" ? (
          <span role="alert">
            Couldn’t complete setup for {task?.name}. Check the runtime,
            available space and file integrity before retrying.
          </span>
        ) : (
          operation?.action === "download" && (
            <span className="ready">Downloaded and verified {task?.name}.</span>
          )
        )}
        {!!pending.length && (
          <p>
            Saved {pending.map((i) => i.name).join(", ")}. Restart the API and
            worker to apply. Reindex changed clip embeddings or regroup affected
            tracks when ready.
          </p>
        )}
      </div>
    </section>
  );
}
