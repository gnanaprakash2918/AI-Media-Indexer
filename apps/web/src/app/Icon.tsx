import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";

// Actions and links own their accessible names. Import each glyph at its call site.
export function Icon({
  icon,
  size = 20,
}: {
  icon: IconSvgElement;
  size?: number;
}) {
  return (
    <HugeiconsIcon
      aria-hidden="true"
      icon={icon}
      size={size}
      strokeWidth={1.8}
    />
  );
}
