import { memo } from "react";
import {
  Captions,
  Clapperboard,
  Image,
  Layers,
  ListVideo,
  Mic,
  Speech,
} from "lucide-react";
import "./signal.css";

const symbols = {
  "All media": Layers,
  Transcript: Captions,
  Voices: Mic,
  "Video frames": Image,
  "Video clips": Clapperboard,
  "Scene + speech": Speech,
  Sequence: ListVideo,
};

// Decorative waves converge on the mode symbol. They never use recording data.
const amplitudes = [1, 3, 7, 4, 2, 8, 14, 9, 5, 10, 6, 2];

export const SearchSignal = memo(function SearchSignal({
  mode,
}: {
  mode: keyof typeof symbols;
}) {
  const ModeIcon = symbols[mode];
  return (
    <svg className="search-signal" viewBox="0 0 196 44" aria-hidden="true">
      {["var(--accent)", "var(--mint)"].map((color, side) => (
        <g key={color} stroke={color} strokeWidth="3.6">
          {amplitudes.map((height, i) => {
            const x = side ? 192 - 6 * i : 4 + 6 * i;
            return (
              <line
                key={x}
                x1={x}
                x2={x}
                y1={22 - height}
                y2={22 + height}
                opacity={0.28 + i * 0.065}
                style={{ animationDelay: i * 23 + "ms" }}
              />
            );
          })}
        </g>
      ))}
      <path
        d="M80 12V5h7m22 0h7v7m0 20v7h-7m-22 0h-7v-7"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.4"
        strokeLinejoin="round"
      />
      <ModeIcon x="86" y="10" size={24} />
    </svg>
  );
});
