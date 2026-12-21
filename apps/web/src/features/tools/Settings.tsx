import { getLevel, levels, setLevel } from "../../telemetry";
import { useState } from "react";
import { Link } from "react-router-dom";
import { useLoad, type ToolProps } from "./RecordingTool";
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

export function Settings({ api, root }: ToolProps) {
  const { value, error } = useLoad<{
    actions: string[];
    speech: boolean;
    channels: string[];
    local_retrieval: boolean;
    local_import: boolean;
  }>(api, "/capabilities");
  return (
    <section className="tool">
      <h1>Settings</h1>
      <ClipSettings />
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
            Recording layout
            <select
              defaultValue={localStorage.getItem("layout") ?? "list"}
              onChange={(e) => localStorage.setItem("layout", e.target.value)}
            >
              <option value="list">List</option>
              <option value="grid">Grid</option>
            </select>
          </label>
          <label className="setting">
            Show captions by default
            <input
              type="checkbox"
              defaultChecked={localStorage.getItem("captions") !== "off"}
              onChange={(e) =>
                localStorage.setItem(
                  "captions",
                  e.target.checked ? "on" : "off",
                )
              }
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
          <p>Files are checked again when a model loads.</p>
          {error ? (
            <p role="alert">Unable to read model status.</p>
          ) : !value ? (
            <p>Checking…</p>
          ) : (
            [
              ["Whisper large-v3-turbo", "Speech", value.speech],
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
                "MiniLM L6",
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
  const { value: videos } = useLoad<{ items: { id: string; title: string }[] }>(
    api,
    "/videos",
  );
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
          value={source}
          onChange={(e) => select(e.target.value)}
        >
          <option value="">All reviewed recordings</option>
          {videos?.items.map((item) => (
            <option key={item.id} value={item.id}>
              {item.title}
            </option>
          ))}
        </select>
      </div>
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
            voice counts describe appearances and turns. The recording selector
            lists the 100 most recent sources.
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
