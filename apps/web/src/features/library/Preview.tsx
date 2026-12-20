import { useEffect, useRef, useState } from "react";
import { Film, Play } from "lucide-react";
import { useParams } from "react-router-dom";
import type { Client } from "../../api/client";

// Only visible posters request playback. Keep a single sampled frame in the
// current library's DOM and release the decoder as soon as the seek completes.
export function Preview({
  api,
  video,
  at,
  box,
  crop = false,
}: {
  api: Client;
  video: string;
  at: number;
  box?: number[];
  crop?: boolean;
}) {
  const { id } = useParams();
  const ref = useRef<HTMLCanvasElement>(null);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !id) return;
    setReady(false);
    const controller = new AbortController();
    const source = document.createElement("video");
    source.muted = true;
    source.playsInline = true;
    function release() {
      source.onloadedmetadata = source.onseeked = source.onerror = null;
      source.removeAttribute("src");
      source.load();
    }
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting || controller.signal.aborted) return;
      observer.disconnect();
      api<{ asset_id: string }>("/videos/" + video + "/playback", {
        signal: controller.signal,
      })
        .then(({ asset_id }) => {
          if (controller.signal.aborted) return;
          source.onloadedmetadata = () => {
            source.currentTime = at / 1000;
          };
          source.onerror = release;
          source.onseeked = () => {
            if (!controller.signal.aborted && source.videoWidth > 0) {
              const context = canvas.getContext("2d");
              if (context) {
                const ratio = Math.min(
                  canvas.width / source.videoWidth,
                  canvas.height / source.videoHeight,
                );
                const width = source.videoWidth * ratio,
                  height = source.videoHeight * ratio;
                context.clearRect(0, 0, canvas.width, canvas.height);
                if (crop && box) {
                  const [x, y, r, b] = box;
                  const w = source.videoWidth,
                    h = source.videoHeight;
                  const size = Math.min(
                    w,
                    h,
                    Math.max((r - x) * w, (b - y) * h) * 1.48,
                  );
                  const left = Math.min(
                    w - size,
                    Math.max(0, ((x + r) * w) / 2 - size / 2),
                  );
                  const top = Math.min(
                    h - size,
                    Math.max(0, ((y + b) * h) / 2 - size / 2),
                  );
                  context.drawImage(
                    source,
                    left,
                    top,
                    size,
                    size,
                    0,
                    0,
                    canvas.width,
                    canvas.height,
                  );
                } else {
                  context.drawImage(
                    source,
                    (canvas.width - width) / 2,
                    (canvas.height - height) / 2,
                    width,
                    height,
                  );
                  if (box) {
                    const [x, y, right, bottom] = box;
                    context.lineWidth = 2;
                    context.strokeStyle = "#66f6d0";
                    context.strokeRect(
                      (canvas.width - width) / 2 + x * width,
                      (canvas.height - height) / 2 + y * height,
                      (right - x) * width,
                      (bottom - y) * height,
                    );
                  }
                }
                setReady(true);
              }
            }
            release();
          };
          source.src = "/api/v1/libraries/" + id + "/media/" + asset_id;
        })
        .catch(release);
    });
    observer.observe(canvas);
    return () => {
      controller.abort();
      observer.disconnect();
      release();
    };
  }, [api, video, at, id, box, crop]);
  return (
    <div className="preview" aria-hidden="true">
      <canvas
        ref={ref}
        width={crop ? 128 : 360}
        height={crop ? 128 : 203}
        data-ready={ready}
      />
      {ready ? (
        !crop && <Play size={16} fill="currentColor" />
      ) : (
        <Film size={19} />
      )}
    </div>
  );
}
