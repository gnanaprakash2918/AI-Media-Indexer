import { memo, useId } from "react";
import "./scene.css";

// A single silhouette per ridge keeps the number of animated layers small.
function forest(points: [number, number][], height: number) {
  let path = "M" + points[0].join(" ");
  for (let i = 1; i < points.length; i++) {
    const [a, b] = points[i - 1];
    const [x, y] = points[i];
    if (x === a) path += `L${x} ${y}`;
    for (let p = a; p < x; p += 3) {
      const base = Math.round(b + ((y - b) * (p - a)) / (x - a));
      const h = Math.round(height * (0.6 + 0.4 * Math.sin(p * 5.2)));
      path += `L${p} ${base}l1 -${h} 2 ${h}`;
    }
  }
  return path + "Z";
}

const headland = forest(
  [
    [369, 184],
    [477, 136],
    [510, 144],
    [537, 142],
    [563, 160],
    [585, 165],
    [610, 177],
    [627, 181],
  ],
  8,
);
const shore = forest(
  [
    [762, 172],
    [804, 162],
    [835, 141],
    [871, 132],
    [927, 95],
    [962, 92],
    [1005, 67],
    [1005, 172],
  ],
  10,
);
const near = forest(
  [
    [832, 226],
    [867, 206],
    [893, 192],
    [929, 180],
    [961, 151],
    [1004, 137],
    [1004, 226],
  ],
  17,
);

export const StudioScene = memo(function StudioScene() {
  const id = useId();
  const paint = (name: string) => `url(#${id}-${name})`;
  return (
    <svg
      className="studio-scene"
      viewBox="0 0 1000 220"
      preserveAspectRatio="xMaxYMid slice"
      aria-hidden="true"
      focusable="false"
    >
      <defs>
        <radialGradient
          id={id + "-sky"}
          cx="71%"
          cy="72%"
          r="52%"
          gradientTransform="translate(0 -.36) scale(1 1.5)"
        >
          <stop stopColor="#fff1ac" />
          <stop offset=".24" stopColor="#ffae76" />
          <stop offset=".48" stopColor="#f1809b" />
          <stop offset=".75" stopColor="#8e72c8" />
          <stop offset="1" stopColor="#37356f" />
        </radialGradient>
        <linearGradient id={id + "-dusk"} x2="0" y2="1">
          <stop stopColor="#242557" />
          <stop offset=".42" stopColor="#733f95" stopOpacity=".06" />
          <stop offset=".8" stopColor="#ff897a" stopOpacity="0" />
        </linearGradient>
        <linearGradient id={id + "-lake"} x2="0" y2="1">
          <stop stopColor="#ffb290" />
          <stop offset=".45" stopColor="#c27fbc" />
          <stop offset="1" stopColor="#55529e" />
        </linearGradient>
        <radialGradient id={id + "-halo"}>
          <stop stopColor="#fff6ba" />
          <stop offset="1" stopColor="#ff9963" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={id + "-slope"} x2="0" y2="1">
          <stop stopColor="#413e86" />
          <stop offset="1" stopColor="#9b6eb2" />
        </linearGradient>
        <linearGradient id={id + "-haze"}>
          <stop offset=".15" stopColor="#14152b" />
          <stop offset=".38" stopColor="#191b39" stopOpacity=".94" />
          <stop offset=".62" stopColor="#26265b" stopOpacity="0" />
        </linearGradient>
        <path
          id={id + "-pine"}
          d="M0 0l-2 13 1-1-4 11 3-1-6 12 4-2-6 12 5-2-7 13 10-3v8h4v-9l10 3-8-12 6 2-7-13 5 3-6-13 3 2-5-12 2 2Z"
        />
      </defs>
      <path fill={paint("sky")} d="M0 0h1000v220H0z" />
      <path fill={paint("dusk")} d="M0 0h1000v220H0z" />
      <g fill="#fff5db" opacity=".8">
        <path d="M581 24l1 3 3 1-3 1-1 3-1-3-3-1 3-1zm266 8 1 3 3 1-3 1-1 3-1-3-3-1 3-1z" />
        <path
          stroke="currentColor"
          strokeWidth="1.6"
          strokeLinecap="round"
          d="M510 21h.1m37 38h.1m6-48h.1m41 53h.1m17-33h.1m22 16h.1m11-35h.1m43 13h.1m65 9h.1m55-20h.1m27 7h.1m47 26h.1m22-31h.1m14 13h.1m53-20h.1"
        />
      </g>
      <g className="scene-sun">
        <circle cx="710" cy="99" r="124" fill={paint("halo")} />
        <circle cx="710" cy="99" r="43" fill="#fff5c6" />
      </g>
      <g className="scene-clouds" fill="#ffdfc0" opacity=".6">
        <path d="M507 82l76-5 20-4 17 2 23-6 18 4 25 2-72 5zm114 17 61-7 26 3-18 1zm99-17 83-11 18 3 32-6 41 4-50 5zM667 114l68-5 19-5 50 3z" />
        <path
          d="M470 46l47-3 29-4 36 2-75 5zm253 4 74-9 26 3zM605 62l60-5-28 5z"
          opacity=".58"
        />
      </g>
      <g className="scene-ridges">
        <path
          fill="#c47eaa"
          d="M486 159V88l47 26 36-12 16 4 16-3 14 7 19-4 12 6 12 1 23 12 14-2 14 7 15-3 19-13 16-1 27-17 18 4 38-17 12 5 38-20v91Z"
        />
        <path
          fill="#9869a8"
          d="M482 161v-30l40-29 17-2 31-12 17 10 12 2 17 12 29 10 26 13 23 2 16 9 36-12 33-25 24-4 49-14 42 4v66Z"
        />
        <path
          fill="#fba597"
          d="m570 88 17 10 12 2 17 12 29 10-32-7-21-12 8 9-23-15 4 8z"
        />
        <path
          fill={paint("slope")}
          d="M355 163V69l38-18 34 8 17 12 18-5 24 9 31-16 11-11 26 22 15 3 13 14 16 6 23 23 15 7 31 19 31 12 19 9zm353 0 40-21 10-12 9-1 31-26 14-6 27-30 18 6 9 12 43-34 16 11 21-6 54-28v135Z"
        />
        <path
          fill="#fba5a0"
          d="m528 48 26 22 15 3 13 14 16 6 23 23-34-20-19-17 6 14-21-22-9-2 12 16-16-10 3 12-20-18 8 1-7-8zm311 19-27 30-14 6-31 26 33-19 14-5 10-14-2 11 12-13-6 2 15-14-6 2zm70-16-43 34 12-5 15-11-4 9z"
        />
        <path
          fill="#564d99"
          d="M382 165V62l106 33 32-4 43 21 19 4 18 14 50 13 39 22zm351 0 24-16 31-7 12-9 22-12 28-19 32-6 15-15 19 2 20-23 18-5 22-21 24-10v141Z"
        />
        <path
          fill="#393774"
          d="M358 169V75l63 2 63 42 31-5 33 16 20 3 30 12 17 2 44 22zm380 0 30-13 18-2 43-25 20-3 40-22 19-2 22-21 27-2 43-26v116Z"
        />
      </g>
      <path fill={paint("lake")} d="M514 159h486v61H514z" />
      <path
        fill="#705caa"
        d="M436 159h225l19 2-56 5 21 3-50 14 25 3-67 34H436zm320 0h244v61H777l40-22-35-5 35-2-22-6 41-4-97-14 20-3-28-2z"
      />
      <g
        className="scene-glints"
        fill="none"
        stroke="#ffefb7"
        strokeLinecap="round"
      >
        <path d="M670 160h77m-66 2h19m4 0h29m-48 2h36m-30 3h33m-54 3h28m4 1h32m-43 3h27m-9 3h29m-63 3h29m-14 4h31m-14 4h21m-39 2h9m-33 4h31m14 1h33m-55 5h31m-24 6h39" />
        <path
          strokeWidth="2"
          d="M695 166h19m-17 3h23m-22 3h12m-8 4h17m-20 6h11m-21 6h9m10 5h12m-9 7h7m-32 10h14"
        />
      </g>
      <path
        fill="none"
        stroke="#f8b5bc"
        opacity=".6"
        d="M653 168h20m93 2h-27m-129 13h65m-44 7h15m104-4h38m-60 15h39m-163 3h70m50 7h16m-89 3h31m71-8h72m-212-31h47m58 4h21"
      />
      <g fill="#262659">
        <path d={headland} />
        <path d={shore} />
        <path
          d="M784 170h216v30l-84-11-83-3 16-3-36-6 21-2-58-1z"
          opacity=".65"
        />
      </g>
      <g className="scene-woods" fill="#14162f">
        <path d={near} />
        <path d="M299 220V90l156 16 32 32 21 9 14 19 30 14 16 13 24 5 15 11 25 4 17 7Z" />
        {[
          [475, 84, 1.2],
          [493, 119, 0.8],
          [512, 103, 1.2],
          [532, 143, 0.8],
          [550, 165, 0.5],
          [568, 173, 0.5],
          [895, 159, 0.68],
          [915, 134, 1],
          [940, 112, 1.16],
          [952, 129, 0.72],
          [974, 62, 1.7],
          [997, 90, 1.2],
        ].map(([x, y, s]) => (
          <use
            key={x}
            href={"#" + id + "-pine"}
            transform={`translate(${x} ${y}) scale(${s})`}
          />
        ))}
      </g>
      <path fill={paint("haze")} d="M0 0h1000v220H0z" />
      <path
        className="scene-birds"
        fill="#252348"
        d="M760 58q5 0 7 3 3-5 9-5-6 2-9 8-2-4-7-6zm17-10q4 0 5 2 2-3 6-3-4 2-6 5zm7 18q4 0 6 2 2-3 7-3-5 2-7 6z"
      />
      <path
        className="scene-focus"
        fill="none"
        stroke="#fff"
        strokeWidth="1.6"
        strokeLinecap="round"
        opacity=".82"
        d="M653 56V42h14m86 0h14v14m0 86v14h-14m-86 0h-14v-14"
      />
    </svg>
  );
});
