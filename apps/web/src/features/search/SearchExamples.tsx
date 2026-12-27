import QuoteUpIcon from "@hugeicons/core-free-icons/QuoteUpIcon";
import FaceIdIcon from "@hugeicons/core-free-icons/FaceIdIcon";
import ClapperboardIcon from "@hugeicons/core-free-icons/ClapperboardIcon";
import { Icon } from "../../app/Icon";

const groups = [
  {
    label: "Spoken words",
    icon: QuoteUpIcon,
    examples: [
      '"Blue Lantern"',
      'Count "Blue Lantern"',
      'When do the subtitles mention "Blue Lantern"?',
    ],
  },
  {
    label: "People and tracks",
    icon: FaceIdIcon,
    examples: ["Face ID 1", "Voice ID 1", "Faces", "Objects"],
  },
  {
    label: "Scenes and sounds",
    icon: ClapperboardIcon,
    examples: ["Scenes", "Screen text", "Detected objects", "Sounds"],
  },
];

type Props = {
  transcriptOnly: boolean;
  onChoose: (sample: string) => void;
};

export function SearchExamples({ transcriptOnly, onChoose }: Props) {
  return (
    <section className="examples" aria-label="Example searches">
      <h2>Try an example</h2>
      {(transcriptOnly ? groups.slice(0, 1) : groups).map(
        ({ label, icon, examples }) => (
          <div key={label}>
            <h3>
              <Icon icon={icon} size={18} />
              {label}
            </h3>
            <div>
              {examples.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => onChoose(sample)}
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>
        ),
      )}
    </section>
  );
}
