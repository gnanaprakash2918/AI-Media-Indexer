import AudioWave01Icon from "@hugeicons/core-free-icons/AudioWave01Icon";
import SubtitleIcon from "@hugeicons/core-free-icons/SubtitleIcon";
import PlaySquareIcon from "@hugeicons/core-free-icons/PlaySquareIcon";
import { Icon } from "../../app/Icon";

export function MediaFan() {
  return (
    <span className="media-fan" aria-hidden="true">
      <Icon icon={AudioWave01Icon} size={26} />
      <Icon icon={SubtitleIcon} size={26} />
      <Icon icon={PlaySquareIcon} size={29} />
    </span>
  );
}
