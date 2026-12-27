import { memo } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import SubtitleIcon from "@hugeicons/core-free-icons/SubtitleIcon";
import ClapperboardIcon from "@hugeicons/core-free-icons/ClapperboardIcon";
import Image02Icon from "@hugeicons/core-free-icons/Image02Icon";
import Layers01Icon from "@hugeicons/core-free-icons/Layers01Icon";
import Playlist01Icon from "@hugeicons/core-free-icons/Playlist01Icon";
import Mic01Icon from "@hugeicons/core-free-icons/Mic01Icon";
import VoiceCommentIcon from "@hugeicons/core-free-icons/VoiceCommentIcon";
import "./signal.css";

export const searchIcons = {
  "All media": Layers01Icon,
  Transcript: SubtitleIcon,
  Voices: Mic01Icon,
  "Video frames": Image02Icon,
  "Video clips": ClapperboardIcon,
  "Scene + speech": VoiceCommentIcon,
  Sequence: Playlist01Icon,
};
export type SearchType = keyof typeof searchIcons;
export const searchTypes = Object.keys(searchIcons) as SearchType[];

// Decorative waves converge on the mode symbol. They never use recording data.
const amplitudes = [1, 3, 7, 4, 2, 8, 14, 9, 5, 10, 6, 2];

export const SearchSignal = memo(function SearchSignal({
  mode,
}: {
  mode: SearchType;
}) {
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
      <HugeiconsIcon
        icon={searchIcons[mode]}
        x="86"
        y="10"
        size={24}
        strokeWidth={1.8}
      />
    </svg>
  );
});
