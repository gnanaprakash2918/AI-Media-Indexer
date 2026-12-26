import { Quote, ScanFace, Clapperboard } from "lucide-react";

const groups = [
  {
    label: "Spoken words",
    icon: Quote,
    examples: [
      '"Blue Lantern"',
      'Count "Blue Lantern"',
      'When do the subtitles mention "Blue Lantern"?',
    ],
  },
  {
    label: "People and tracks",
    icon: ScanFace,
    examples: ["Face ID 1", "Voice ID 1", "Faces", "Objects"],
  },
  {
    label: "Scenes and sounds",
    icon: Clapperboard,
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
        ({ label, icon: Icon, examples }) => (
          <div key={label}>
            <h3>
              <Icon size={17} aria-hidden />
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
