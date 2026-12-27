import { useEffect, useState } from "react";
import { formatElapsed, parseElapsed } from "./clock";

type Tile = { start: number; end: number; file: string; x: number; y: number };

function tiles(vtt: string) {
  const pattern =
    /^([\d:.]+) --> ([\d:.]+)\r?\nsprites\/(sprites_\d{4}\.jpg)#xywh=(\d+),(\d+),160,90\r?$/gm;
  return Array.from(vtt.matchAll(pattern), ([, start, end, file, x, y]) => ({
    start: parseElapsed(start),
    end: parseElapsed(end),
    file,
    x: Number(x),
    y: Number(y),
  }));
}

export function SeekPreview({
  base,
  at,
  duration,
}: {
  base: string;
  at: number;
  duration: number;
}) {
  const [map, setMap] = useState<Tile[]>([]);
  const [sheet, setSheet] = useState<string>();
  const [loaded, setLoaded] = useState<string>();
  useEffect(() => {
    const request = new AbortController();
    fetch(base + "/sprites.vtt", { cache: "no-store", signal: request.signal })
      .then((res) => (res.ok ? res.text() : ""))
      .then((text) => setMap(tiles(text)))
      .catch(() => setMap([]));
    return () => request.abort();
  }, [base]);
  const tile = map.find((t) => t.start <= at && at < t.end);
  const file = tile?.file;
  useEffect(() => {
    const timer = window.setTimeout(() => setSheet(file), 120);
    return () => window.clearTimeout(timer);
  }, [file]);
  if (!tile || sheet !== file) return null;
  return (
    <div
      aria-hidden="true"
      className="seek-preview"
      style={{
        left: "clamp(80px, " + (at / duration) * 100 + "%, 100% - 80px)",
        visibility: loaded === file ? "visible" : "hidden",
      }}
    >
      <div>
        <img
          key={tile.file}
          src={base + "/sprites/" + tile.file}
          alt=""
          style={{ left: -tile.x, top: -tile.y }}
          onLoad={() => setLoaded(tile.file)}
          onError={() => setLoaded(undefined)}
        />
      </div>
      <span className="timecode">{formatElapsed(tile.start)}</span>
    </div>
  );
}
