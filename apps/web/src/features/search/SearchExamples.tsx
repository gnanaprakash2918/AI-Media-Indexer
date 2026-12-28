import { useId, useRef, useState } from "react";
import { Minus, Plus } from "lucide-react";
import QuoteUpIcon from "@hugeicons/core-free-icons/QuoteUpIcon";
import FaceIdIcon from "@hugeicons/core-free-icons/FaceIdIcon";
import ClapperboardIcon from "@hugeicons/core-free-icons/ClapperboardIcon";
import { Icon } from "../../app/Icon";

const groups = [
  {
    label: "Spoken words",
    icon: QuoteUpIcon,
    examples: ['"Blue Lantern"', 'Count "Blue Lantern"'],
    more: ['When do the subtitles mention "Blue Lantern"?'],
  },
  {
    label: "People and tracks",
    icon: FaceIdIcon,
    examples: ["Face ID 1", "Voice ID 1"],
    more: ["Faces", "Objects"],
  },
  {
    label: "Scenes and sounds",
    icon: ClapperboardIcon,
    examples: ["Scenes", "Sounds"],
    more: ["Screen text", "Detected objects"],
  },
];

type Props = {
  transcriptOnly: boolean;
  onChoose: (sample: string) => void;
};

export function SearchExamples({ transcriptOnly, onChoose }: Props) {
  const [expanded, setExpanded] = useState(false);
  const id = useId();
  const toggle = useRef<HTMLButtonElement>(null);
  const visible = transcriptOnly ? groups.slice(0, 1) : groups;
  function suggestion(sample: string) {
    return (
      <button type="button" key={sample} onClick={() => onChoose(sample)}>
        {sample}
      </button>
    );
  }
  return (
    <section
      className="examples"
      aria-label="Example searches"
      onKeyDown={(event) => {
        if (event.key === "Escape" && expanded && !transcriptOnly) {
          toggle.current?.focus();
          setExpanded(false);
        }
      }}
    >
      <header>
        <h2>Try an example</h2>
        {!transcriptOnly && (
          <button
            ref={toggle}
            className="examples-toggle"
            type="button"
            aria-expanded={expanded}
            aria-controls={id}
            onClick={() => setExpanded(!expanded)}
          >
            <span className="swap-glyph" aria-hidden="true">
              <Plus size={17} />
              <Minus size={17} />
            </span>
            {expanded ? "Fewer examples" : "More examples"}
          </button>
        )}
      </header>
      <div className="example-groups" id={id}>
        {visible.map(({ label, icon, examples, more }) => (
          <div className="example-group" key={label}>
            <h3>
              <Icon icon={icon} size={18} />
              {label}
            </h3>
            <div className="example-choices">
              {examples.map(suggestion)}
              {transcriptOnly && more.map(suggestion)}
            </div>
            {!transcriptOnly && (
              <div
                className="extra-examples"
                inert={!expanded}
                aria-hidden={!expanded}
              >
                <div>
                  <div className="example-choices">{more.map(suggestion)}</div>
                </div>
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}
