import { useLoad } from "../../api/useLoad";
import { RequestError, type Library } from "../../api/client";
import { ModelManager } from "./ModelManager";
import { useRecordingLabel } from "../library/useRecordingLabel";
import { setCaptions, useCaptions } from "../review/Captions";
import { getLevel, levels, setLevel } from "../../telemetry";
import { useState } from "react";
import { Link } from "react-router-dom";
import type { ToolProps } from "./RecordingTool";
import { Settings2, Microchip, Clapperboard, RotateCcw } from "lucide-react";
import {
  defaultSeconds,
  maxSeconds,
  readContext,
  saveContext,
  validSeconds,
} from "../search/clipBounds";

function ClipSettings() {
  const [draft, setDraft] = useState(() => {
    const { before, after } = readContext();
    return { before: String(before), after: String(after) };
  });
  const [failed, setFailed] = useState(false);
  const valid = (s: string) => s !== "" && validSeconds(Number(s));
  const invalid = !valid(draft.before) || !valid(draft.after);
  function update(next: typeof draft) {
    setDraft(next);
    if (!valid(next.before) || !valid(next.after)) return;
    try {
      saveContext({ before: Number(next.before), after: Number(next.after) });
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }
  return (
    <section className="panel card clip-settings" aria-label="Clip previews">
      <h2 className="row">
        <Clapperboard size={19} /> Clip previews
      </h2>
      <p>
        Choose how much to play around each search match. Use 0 to skip either
        side.
      </p>
      <div className="row">
        {(["before", "after"] as const).map((side) => (
          <label key={side}>
            Seconds {side} match
            <input
              type="number"
              inputMode="decimal"
              min={0}
              max={maxSeconds}
              step="any"
              value={draft[side]}
              aria-invalid={!valid(draft[side])}
              aria-describedby="clip-pref-note"
              onChange={(e) => update({ ...draft, [side]: e.target.value })}
            />
          </label>
        ))}
        <button
          type="button"
          onClick={() =>
            update({
              before: String(defaultSeconds),
              after: String(defaultSeconds),
            })
          }
        >
          <RotateCcw size={15} /> Reset to {defaultSeconds} seconds
        </button>
      </div>
      <small id="clip-pref-note" role={invalid || failed ? "alert" : undefined}>
        {invalid
          ? "Enter 0 to " +
            maxSeconds +
            " seconds with up to three decimal places. Changes haven’t been saved."
          : failed
            ? "Couldn’t save these settings. Check browser storage."
            : "0–" +
              maxSeconds +
              " seconds per side. Changes save automatically in this browser."}
      </small>
    </section>
  );
}

type LibraryProps = {
  library: Library;
  saveLibrary: (name: string, create: boolean) => Promise<void>;
};

export function LibrarySettings({ library, saveLibrary }: LibraryProps) {
  const [create, setCreate] = useState(false);
  const [name, setName] = useState(library.title);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  return (
    <form
      className="panel card clip-settings"
      aria-label="Manage libraries"
      onSubmit={async (event) => {
        event.preventDefault();
        if (busy || !name.trim()) return;
        setBusy(true);
        setMessage("");
        try {
          await saveLibrary(name.trim(), create);
          setMessage(
            create
              ? "Library created. Select it from the Library menu."
              : "Library renamed.",
          );
          setName(create ? "" : name.trim());
        } catch (error) {
          setMessage(
            error instanceof RequestError && error.status === 409
              ? "Choose a different name. This one is in use."
              : "Unable to save. Check the name and try again.",
          );
        } finally {
          setBusy(false);
        }
      }}
    >
      <h2>Libraries</h2>
      <div className="row">
        <label>
          Action
          <select
            disabled={busy}
            value={create ? "create" : "rename"}
            onChange={(e) => {
              const creating = e.target.value === "create";
              setCreate(creating);
              setName(creating ? "" : library.title);
              setMessage("");
            }}
          >
            <option value="rename">Rename current library</option>
            <option value="create">Create empty library</option>
          </select>
        </label>
        <label>
          Library name
          <input
            required
            maxLength={255}
            disabled={busy}
            value={name}
            onChange={(e) => {
              setName(e.target.value);
              setMessage("");
            }}
          />
        </label>
        <button
          disabled={
            busy || !name.trim() || (!create && name.trim() === library.title)
          }
        >
          {create ? "Create library" : "Rename library"}
        </button>
      </div>
      <small role="status">{message}</small>
    </form>
  );
}

export function Settings({
  api,
  root,
  library,
  saveLibrary,
}: ToolProps & LibraryProps) {
  const captions = useCaptions();
  const { value, error } = useLoad<{
    actions: string[];
    speech: boolean;
    channels: string[];
    local_retrieval: boolean;
    local_import: boolean;
    manage_models?: boolean;
    manage_libraries?: boolean;
  }>(api, "/capabilities");
  return (
    <section className="tool">
      <h1>Settings</h1>
      <ClipSettings />
      {value?.manage_libraries && (
        <LibrarySettings
          key={library.id}
          library={library}
          saveLibrary={saveLibrary}
        />
      )}
      {value?.local_import && value.actions.includes("review") && (
        <IndexCounts api={api} root={root} />
      )}
      <div className="tool-split">
        <section className="panel card">
          <h2 className="row">
            <Settings2 size={19} /> Workspace
          </h2>
          <p>Preferences are saved in this browser.</p>
          <label className="setting">
            Show captions by default
            <input
              type="checkbox"
              checked={captions}
              onChange={(e) => setCaptions(e.target.checked)}
            />
          </label>
          <label className="setting">
            Browser log level
            <select
              defaultValue={getLevel()}
              onChange={(e) => setLevel(e.target.value)}
            >
              {levels.map((level) => (
                <option key={level} value={level}>
                  {level}
                </option>
              ))}
            </select>
          </label>
          <small>
            Open the browser console to see diagnostics. Choose DEBUG and enable
            verbose messages for request timings.
          </small>
          {value?.local_import && (
            <p>
              One local owner opens automatically. Anyone with access to this
              computer’s local app can open the library.
            </p>
          )}
          <Link className="accent" to={root + "/privacy"}>
            Review permissions
          </Link>
        </section>
        <section className="panel card">
          <h2 className="row">
            <Microchip size={19} /> Local models
          </h2>
          {value?.manage_models ? (
            <ModelManager api={api} />
          ) : (
            <p>Files are checked again when a model loads.</p>
          )}
          {error ? (
            <p role="alert">Unable to read model status.</p>
          ) : !value ? (
            <p>Checking…</p>
          ) : (
            [
              ["Whisper", "Speech", value.speech],
              [
                "Qwen3-VL 2B",
                "Ask AI evidence checks",
                value.channels.includes("rag"),
              ],
              ["SigLIP 2", "Video frames", value.local_retrieval],
              [
                "BGE-M3",
                "Transcript similarity",
                value.channels.includes("text_index"),
              ],
              [
                "MiniLM",
                "Search reranking",
                value.channels.includes("reranker"),
              ],
              [
                "SAM 2.1 Tiny",
                "Object tracking and masks",
                value.channels.includes("mask"),
              ],
              [
                "YOLOX-S",
                "Object detection",
                value.channels.includes("object"),
              ],
              [
                "Zipformer Small",
                "Sound events",
                value.channels.includes("sound"),
              ],
              ["RapidOCR", "Screen text", value.channels.includes("ocr")],
              [
                value.channels.includes("face_query_decompose")
                  ? "ArcFace"
                  : value.channels.includes("edgeface")
                    ? "EdgeFace Base"
                    : "SFace",
                "Face comparison",
                value.channels.includes("face_comparison"),
              ],
              [
                value.channels.includes("face_query_decompose")
                  ? "ArcFace + HDBSCAN · EdgeFace + SFace"
                  : value.channels.includes("face_dbscan_edge")
                    ? "SFace + DBSCAN + EdgeFace Base"
                    : "SFace + DBSCAN",
                "Automatic face grouping",
                value.channels.includes("face_dbscan"),
              ],
              [
                value.channels.includes("face_query_decompose")
                  ? "SCRFD 10G"
                  : "YuNet",
                "Face tracking",
                value.channels.includes("face"),
              ],
              [
                value.channels.includes("voice_main")
                  ? "Pyannote 3.1 + WeSpeaker"
                  : value.channels.includes("voice_hybrid")
                    ? "Pyannote 3.0 + ERes2Net + WeSpeaker"
                    : value.channels.includes("voice_wespeaker")
                      ? "Pyannote 3.0 + WeSpeaker (ONNX)"
                      : "Pyannote + 3D-Speaker",
                "Speaker diarization",
                value.channels.includes("voice"),
              ],
            ].map(([name, task, on]) => (
              <div className="setting" key={String(name)}>
                <div>
                  <b>{name}</b>
                  <small>{task}</small>
                </div>
                <span className={on ? "ready" : ""}>
                  {on ? "Available" : "Unavailable"}
                </span>
              </div>
            ))
          )}
        </section>
      </div>
    </section>
  );
}

const metrics = {
  recordings: "Recordings",
  frames: "Indexed frames",
  cues: "Transcript cues",
  scene: "Scenes",
  ocr: "Screen text spans",
  object: "Detected object clips",
  sound: "Sound events",
  detections: "Face detections",
  face: "Face appearances",
  voice: "Speaker turns",
  mask: "Mask clips",
};
function IndexCounts({ api, root }: ToolProps) {
  const [source, select] = useState("");
  const { value: videos, error: catalogError } = useLoad<{
    items: { id: string; title: string }[];
  }>(api, "/videos?view=names");
  const label = useRecordingLabel(videos?.items);
  const { value, error } = useLoad<Record<string, number>>(
    api,
    source ? "/stats?video_id=" + source : "/stats",
  );
  return (
    <section className="panel card" aria-label="Index coverage">
      <div className="setting">
        <h2>Index coverage</h2>
        <select
          aria-label="Index coverage source"
          disabled={!videos}
          value={source}
          onChange={(e) => select(e.target.value)}
        >
          <option value="">All reviewed recordings</option>
          {videos?.items.map((item) => (
            <option key={item.id} value={item.id}>
              {label(item)}
            </option>
          ))}
        </select>
      </div>
      {catalogError && (
        <p role="alert">
          Could not load the recording list. Showing library totals.
        </p>
      )}
      {error ? (
        <p role="alert">Unable to load index counts for this selection.</p>
      ) : !value ? (
        <p>Checking the index…</p>
      ) : (
        <>
          <dl className="index-counts">
            {Object.entries(metrics).map(([key, title]) => (
              <div key={key}>
                <dt>{title}</dt>
                <dd>{value[key]?.toLocaleString() ?? "Unavailable"}</dd>
              </div>
            ))}
          </dl>
          <p>
            Counts include published evidence in the current index. Face and
            voice counts describe appearances and turns.
          </p>
          {source && (
            <Link
              className="accent"
              to={root + "/video/" + source + "/review?at=0"}
            >
              Open recording
            </Link>
          )}
          {!value.frames && !!value.recordings && (
            <p>
              There are no indexed frames in this selection. For video, check
              the frame model below and use the dashboard to rebuild the frame
              index.
            </p>
          )}
        </>
      )}
    </section>
  );
}
