import React from "react";

interface IconProps {
  size?: number;
  className?: string;
}

const BaseSvg: React.FC<IconProps & { children: React.ReactNode }> = ({
  size = 18,
  className = "ui-icon",
  children,
}) => (
  <svg
    aria-hidden="true"
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth={1.85}
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
  >
    {children}
  </svg>
);

export const DashboardIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <rect x="3" y="3" width="7" height="9" rx="1.5" />
    <rect x="14" y="3" width="7" height="5" rx="1.5" />
    <rect x="14" y="12" width="7" height="9" rx="1.5" />
    <rect x="3" y="16" width="7" height="5" rx="1.5" />
  </BaseSvg>
);

export const SearchIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <circle cx="11" cy="11" r="7" />
    <path d="m20 20-3.5-3.5" />
  </BaseSvg>
);

export const IngestIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <path d="M12 16V4" />
    <path d="m7 9 5-5 5 5" />
    <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
  </BaseSvg>
);

export const FacesIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <circle cx="12" cy="8" r="4" />
    <path d="M5 20a7 7 0 0 1 14 0" />
  </BaseSvg>
);

export const VoicesIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
    <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
    <line x1="12" x2="12" y1="19" y2="22" />
  </BaseSvg>
);

export const AgentIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <rect x="3" y="7" width="18" height="12" rx="3" />
    <path d="M12 3v4" />
    <circle cx="9" cy="13" r="1" fill="currentColor" />
    <circle cx="15" cy="13" r="1" fill="currentColor" />
  </BaseSvg>
);

export const SettingsIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <circle cx="12" cy="12" r="3" />
    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
  </BaseSvg>
);

export const SunIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <circle cx="12" cy="12" r="4" />
    <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
  </BaseSvg>
);

export const MoonIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />
  </BaseSvg>
);

export const MenuIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <line x1="4" x2="20" y1="6" y2="6" />
    <line x1="4" x2="20" y1="12" y2="12" />
    <line x1="4" x2="20" y1="18" y2="18" />
  </BaseSvg>
);

export const ChevronLeftIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <path d="m15 18-6-6 6-6" />
  </BaseSvg>
);

export const ChevronRightIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <path d="m9 18 6-6-6-6" />
  </BaseSvg>
);

export const PlayIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <polygon points="6 3 20 12 6 21 6 3" />
  </BaseSvg>
);

export const CloseIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <path d="M18 6 6 18M6 6l12 12" />
  </BaseSvg>
);

export const VideoIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <rect x="2" y="6" width="14" height="12" rx="2" />
    <path d="m16 10 6-3v10l-6-3Z" />
  </BaseSvg>
);

export const EventIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <rect x="3" y="5" width="18" height="14" rx="2" />
    <path d="M7 15h4M7 11h10" />
  </BaseSvg>
);

export const EntityIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Z" />
    <path d="M12 12 20 7.5M12 12v9M12 12 4 7.5" />
  </BaseSvg>
);

export const TimestampIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <circle cx="12" cy="12" r="9" />
    <path d="M12 7v5l3 2" />
  </BaseSvg>
);

export const SparkleIcon: React.FC<IconProps> = (props) => (
  <BaseSvg {...props}>
    <path d="m12 3 1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3Z" />
  </BaseSvg>
);
