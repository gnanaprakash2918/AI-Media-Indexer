import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { AudioLines, ScanSearch } from "lucide-react";
import { post, type Client } from "../../api/client";
import type { components } from "../../api/generated";
import { RecordingAccess } from "../library/RecordingShelf";
import { Preview } from "../library/Preview";
import { Clip, timeSpan } from "./Clip";
import { comparisonProblem, withComparisonSlot } from "./comparison";
import { nameKey } from "./TrackName";
import { cluster, type Track } from "./TrackGroups";
import { indexingTracks, type Source } from "./Tracks";

export const NameSources = createContext<Source[]>([]);
type Group = components["schemas"]["NameGroup"];
type Candidate = { group: Group; title: string; label: string; clips: number };
type Sample = {
  index: number;
  start_ms: number;
  end_ms: number;
  at: number;
  box?: number[];
};
type Response = { anchor?: Sample; items: Sample[]; unusable?: boolean };
type Match = Candidate & { sample: Sample };
const decision = "reviewed_local_nonpersonal";

function candidate(video_id: string, title: string, rows: Track[]): Candidate {
  return {
    group: {
      video_id,
      group_id: rows[0].group_id,
      members: rows.map(({ id, revision }) => ({ id, revision })),
    },
    title,
    label: rows[0].label,
    clips: rows.reduce((total, row) => total + row.count, 0),
  };
}

function Example({ api, match }: { api: Client; match: Match }) {
  const { sample, title, group, label, clips } = match;
  const { video_id } = group;
  return (
    <>
      {sample.box ? (
        <span className="map-face">
          <Preview
            api={api}
            video={video_id}
            at={sample.at}
            box={sample.box}
            crop
          />
        </span>
      ) : (
        <AudioLines size={26} />
      )}
      <div>
        <strong>{title}</strong>
        <small>
          {label} · {clips} {clips === 1 ? "clip" : "clips"} ·{" "}
          {video_id.slice(0, 6)}
        </small>
        <small>{timeSpan(sample.start_ms, sample.end_ms)}</small>
        <Clip api={api} channel="tracks" hit={{ video_id, title, ...sample }} />
      </div>
    </>
  );
}

export function useNameMatches(
  api: Client,
  video: string,
  kind: "face" | "voice",
  rows: Track[],
  name: string,
  enabled: boolean,
  saving: boolean,
) {
  const library = useContext(NameSources);
  const { generation, review } = useContext(RecordingAccess);
  const label = name.trim();
  const candidates = useMemo(() => {
    if (!review || !enabled || rows.length > 1000) return [];
    return library.flatMap((source) => {
      if (
        source.video_id === video ||
        indexingTracks(source) ||
        source.tracks.some((t) => nameKey(t.label) === nameKey(label))
      )
        return [];
      return [...cluster(source.tracks, kind).values()]
        .filter(
          (group) =>
            group.length <= 1000 &&
            group.every(
              (t) =>
                t.state === "estimated" &&
                (t.label === t.original ||
                  /^(face|voice) cluster \d+$/i.test(t.label)),
            ),
        )
        .map((group) => candidate(source.video_id, source.title, group));
    });
  }, [review, enabled, library, video, kind, rows.length, label]);
  const [anchor, showAnchor] = useState<Match>();
  const [matches, show] = useState<Match[]>([]);
  const [selected, choose] = useState<Group[]>([]);
  const [status, report] = useState("");
  const [running, run] = useState(false);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    showAnchor(undefined);
    show([]);
    choose([]);
    report("");
    run(false);
    return () => controller.current?.abort();
  }, [api, video, kind, rows[0].group_id, label, generation, review, enabled]);

  async function find() {
    const source = library.find((s) => s.video_id === video);
    if (!source || !label || running) return;
    const origin = candidate(video, source.title, rows);
    const { signal } = (controller.current = new AbortController());
    run(true);
    choose([]);
    show([]);
    showAnchor(undefined);
    let found = 0;
    try {
      for (let offset = 0; offset < candidates.length;) {
        const batch = [origin];
        let members = rows.length;
        while (
          offset < candidates.length &&
          batch.length <= 64 &&
          members + candidates[offset].group.members.length <= 5000
        ) {
          members += candidates[offset].group.members.length;
          batch.push(candidates[offset++]);
        }
        const message =
          "Checking " +
          (offset - batch.length + 2) +
          "–" +
          offset +
          " of " +
          candidates.length +
          " groups…";
        report(message);
        const response = await withComparisonSlot(
          signal,
          (busy) => report(busy ? "Waiting for another comparison…" : message),
          () =>
            api<Response>("/tracks/" + kind + "/name-matches", {
              ...post({ decision, groups: batch.map((c) => c.group) }),
              signal,
            }),
        );
        if (signal.aborted) return;
        if (response.unusable) {
          report(
            kind === "face"
              ? "No clear face sample for this group."
              : "No usable isolated speech for this voice.",
          );
          return;
        }
        if (response.anchor) showAnchor({ ...origin, sample: response.anchor });
        const next = response.items.map((sample) => ({
          ...batch[sample.index],
          sample,
        }));
        found += next.length;
        show((prior) => prior.concat(next));
      }
      report(
        found
          ? "Review each clip. Choose up to one group per video."
          : "No likely matches among the available unnamed groups.",
      );
    } catch (error) {
      if (!signal.aborted) {
        show([]);
        showAnchor(undefined);
        choose([]);
        report(comparisonProblem(error, kind, true));
      }
    } finally {
      if (!signal.aborted) run(false);
    }
  }
  const limit = selected.length >= 64;
  const size = selected.reduce((n, g) => n + g.members.length, rows.length);
  const panel = candidates.length > 0 && (
    <section className="name-matches" aria-label="Other videos">
      {running ? (
        <button
          type="button"
          onClick={() => {
            controller.current?.abort();
            run(false);
            report("Stopped. Only the groups checked so far are shown.");
          }}
        >
          Stop comparison
        </button>
      ) : (
        <button type="button" onClick={find} disabled={saving || !label}>
          <ScanSearch size={16} /> Find matches in other videos
        </button>
      )}
      {status && <small role="status">{status}</small>}
      {matches.length > 0 && (
        <>
          {anchor && (
            <div className="name-example">
              <Example api={api} match={anchor} />
            </div>
          )}
          <div className="name-options">
            {matches.map((match) => {
              const { group } = match;
              const current = selected.find(
                (g) => g.video_id === group.video_id,
              );
              const checked = current?.group_id === group.group_id;
              return (
                <div className="name-example" key={group.group_id}>
                  <input
                    type="checkbox"
                    aria-label={
                      "Apply " +
                      label +
                      " to " +
                      match.label +
                      " in " +
                      match.title +
                      " " +
                      group.video_id.slice(0, 6)
                    }
                    checked={checked}
                    disabled={
                      saving ||
                      (!checked &&
                        (!!current ||
                          limit ||
                          size + group.members.length > 5000))
                    }
                    onChange={() =>
                      choose(
                        checked
                          ? selected.filter((g) => g !== current)
                          : [...selected, group],
                      )
                    }
                  />
                  <Example api={api} match={match} />
                </div>
              );
            })}
          </div>
          {limit && (
            <small>Save these selections before naming more videos.</small>
          )}
        </>
      )}
    </section>
  );
  return {
    panel,
    running,
    count: selected.length,
    confirm: () =>
      api(
        "/tracks/" + kind + "/confirm-name",
        post({
          decision,
          label,
          groups: [candidate(video, "", rows).group, ...selected],
        }),
      ),
  };
}
