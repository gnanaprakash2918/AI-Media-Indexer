import { Link } from "react-router-dom";
import { useLoad, type ToolProps } from "./RecordingTool";
import { Settings2, Microchip } from "lucide-react";
export function Settings({ api, root }: ToolProps) {
  const { value, error } = useLoad<{
    speech: boolean;
    channels: string[];
    local_retrieval: boolean;
    local_import: boolean;
  }>(api, "/capabilities");
  return (
    <section className="tool">
      <h1>Settings</h1>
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
              ["SigLIP 2", "Video frames", value.local_retrieval],
              ["BGE-M3", "Transcript similarity", value.local_retrieval],
              [
                "SAM 2.1 Tiny",
                "Object tracking and masks",
                value.channels.includes("mask"),
              ],
              ["YuNet", "Face tracking", value.channels.includes("face")],
              [
                "Pyannote + 3D-Speaker",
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
