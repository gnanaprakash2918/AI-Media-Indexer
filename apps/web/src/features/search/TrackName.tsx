import {
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ComponentPropsWithRef,
} from "react";
import type { Client } from "../../api/client";
import { RecordingAccess } from "../library/RecordingShelf";
import type { Track } from "./TrackGroups";
import "./trackName.css";

type Kind = "face" | "voice";
export type Suggestion = { name: string; source: string };
export const nameKey = (name: string) => name.trim().normalize().toLowerCase();

// One lookup per open editor, shared by all its inputs. Never persist these
// labels in view history or send the reviewer's keystrokes to the server.
export function useTrackNames(
  api: Client,
  video: string,
  kind: Kind,
  groups: Map<string, Track[]>,
  editing: boolean,
) {
  const { generation, review } = useContext(RecordingAccess);
  const other = kind === "face" ? "voice" : "face";
  const path =
    editing && review ? "/videos/" + video + "/tracks/" + other + "/names" : "";
  const [result, set] = useState<{
    path: string;
    generation: string | null;
    api: Client;
    names: string[];
  }>();
  useEffect(() => {
    set(undefined);
    if (!path) return;
    const ac = new AbortController();
    api<string[]>(path, { signal: ac.signal })
      .then((names) => {
        if (!ac.signal.aborted) set({ path, generation, api, names });
      })
      .catch(() => {
        // Suggestions are optional. Keep manual entry and merges available.
        if (!ac.signal.aborted) set(undefined);
      });
    return () => ac.abort();
  }, [api, path, generation]);
  return useMemo(() => {
    if (
      result?.path !== path ||
      result.api !== api ||
      result.generation !== generation
    )
      return [];
    // An occupied name must only appear as an explicit same-kind merge.
    const used = new Set(
      Array.from(groups.values(), (rows) => nameKey(rows[0].label)),
    );
    const options: Suggestion[] = [];
    for (const name of result.names) {
      const id = nameKey(name);
      if (!id || used.has(id)) continue;
      used.add(id);
      options.push({
        name,
        source: other === "face" ? "Face name" : "Voice name",
      });
    }
    return options;
  }, [api, path, generation, groups, other, result]);
}

type Props = Omit<ComponentPropsWithRef<"input">, "value" | "onChange"> & {
  value: string;
  change: (value: string) => void;
  options: Suggestion[];
};

function matches(options: Suggestion[], value: string) {
  const query = nameKey(value);
  const prefix: Suggestion[] = [];
  const rest: Suggestion[] = [];
  for (const option of options) {
    const name = nameKey(option.name);
    if (name.startsWith(query)) prefix.push(option);
    else if (rest.length < 6 && name.includes(query)) rest.push(option);
    if (prefix.length === 6) break;
  }
  return prefix.concat(rest).slice(0, 6);
}

export function TrackName({
  value,
  change,
  options,
  onKeyDown,
  ...input
}: Props) {
  const id = useId();
  const menu = useRef<HTMLUListElement>(null);
  const [open, show] = useState(false);
  const [active, highlight] = useState(-1);
  const rows = open ? matches(options, value) : [];
  const visible = rows.length > 0;
  function toggle(expanded: boolean) {
    show(expanded);
    highlight(-1);
  }
  function pick(name: string) {
    change(name);
    toggle(false);
  }
  useLayoutEffect(() => {
    menu.current?.children[active]?.scrollIntoView({ block: "nearest" });
  }, [active]);
  return (
    <>
      <input
        {...input}
        role="combobox"
        autoComplete="off"
        maxLength={64}
        aria-autocomplete="list"
        aria-expanded={visible}
        aria-controls={visible ? id : undefined}
        aria-activedescendant={rows[active] ? id + "-" + active : undefined}
        value={value}
        onFocus={() => toggle(true)}
        onClick={() => toggle(true)}
        onBlur={(e) => {
          // Keep the dialog buttons under the pointer until the click lands.
          if (
            e.relatedTarget instanceof HTMLButtonElement &&
            e.currentTarget.closest("dialog")
          )
            return;
          toggle(false);
        }}
        onChange={(e) => {
          change(e.target.value);
          toggle(true);
        }}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing) return;
          if (visible && e.key === "Escape") {
            e.preventDefault();
            toggle(false);
          } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            const size = open ? rows.length : matches(options, value).length;
            if (!size) return;
            e.preventDefault();
            show(true);
            highlight(
              e.key === "ArrowDown"
                ? (active + 1) % size
                : active <= 0
                  ? size - 1
                  : active - 1,
            );
          } else if (e.key === "Enter" && rows[active]) {
            e.preventDefault();
            pick(rows[active].name);
          } else onKeyDown?.(e);
        }}
      />
      {visible && (
        <ul
          ref={menu}
          id={id}
          role="listbox"
          aria-label="Saved names"
          className="track-names"
        >
          {rows.map(({ name, source }, i) => (
            <li
              role="option"
              key={name}
              id={id + "-" + i}
              aria-selected={i === active}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => pick(name)}
            >
              <bdi>{name}</bdi>
              <small>{source}</small>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
