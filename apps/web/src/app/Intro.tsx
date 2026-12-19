import { ArrowRight, UserRound, ShieldCheck } from "lucide-react";

function Signal() {
  return (
    <svg className="signal" viewBox="0 0 480 96" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="signal" x1="0" x2="1">
          <stop stopColor="var(--accent)" stopOpacity="0" />
          <stop offset=".37" stopColor="var(--accent)" />
          <stop offset=".64" stopColor="var(--rose)" />
          <stop offset="1" stopColor="var(--rose)" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path
        stroke="url(#signal)"
        strokeLinecap="round"
        strokeWidth="3"
        d={Array.from({ length: 81 }, (_, i) => {
          const x = i * 6;
          if (Math.abs(x - 240) < 56) return "";
          const h =
            1 +
            Math.round(
              (6 + 25 * Math.sin(i * 0.13) ** 4 + 10 * Math.cos(i * 0.4) ** 2) *
                (0.38 + 0.62 * Math.sin(i * 1.31) ** 2),
            );
          return "M" + x + " " + (48 - h) + "v" + 2 * h;
        }).join("")}
      />
      <rect
        x="200"
        y="8"
        width="80"
        height="80"
        rx="22"
        fill="var(--soft)"
        stroke="var(--line)"
      />
      <path
        d="M217 38v-9h10m26 0h10v9m0 20v9h-10m-26 0h-10v-9"
        stroke="var(--accent)"
        strokeWidth="3.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M233 36v24l19-12z"
        fill="var(--accent)"
        stroke="var(--accent)"
        strokeWidth="3"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function Intro({
  role,
  choose,
  enter,
}: {
  role: string;
  choose: (role: string) => void;
  enter: () => void;
}) {
  return (
    <section className="welcome">
      <Signal />
      <h1>
        Find moments <span>in your media.</span>
      </h1>
      <p>Search subtitles and jump straight to the matching frame.</p>
      <form
        className="access"
        onSubmit={(e) => {
          e.preventDefault();
          enter();
        }}
      >
        <label>
          <UserRound size={18} />
          <select
            aria-label="Fixture role"
            value={role}
            onChange={(e) => choose(e.target.value)}
          >
            {["Reviewer", "Viewer", "Operator", "Administrator"].map((r) => (
              <option value={r.toLowerCase()} key={r}>
                {r}
              </option>
            ))}
          </select>
        </label>
        <button className="primary">
          Enter studio <ArrowRight size={18} />
        </button>
      </form>
      <small>
        <ShieldCheck size={15} /> Local demo with synthetic recordings
      </small>
    </section>
  );
}
