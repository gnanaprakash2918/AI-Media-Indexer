import {
  createContext,
  useContext,
  useLayoutEffect,
  useRef,
  useState,
  type ComponentType,
} from "react";
import { Play } from "lucide-react";
import AudioWave01Icon from "@hugeicons/core-free-icons/AudioWave01Icon";
import Film01Icon from "@hugeicons/core-free-icons/Film01Icon";
import { Icon } from "../../app/Icon";
import { useParams } from "react-router-dom";
import type { Client } from "../../api/client";

export const PosterOverlay = createContext<ComponentType<{
  api: Client;
  video: string;
  at: number;
  aspect: number;
}> | null>(null);

// Only visible posters request playback. Keep a single sampled frame in the
// current library's DOM and release the decoder as soon as the seek completes.
export function Preview({
  api,
  video,
  at,
  asset,
  audioFile = false,
  box,
  crop = false,
}: {
  api: Client;
  video: string;
  at: number;
  // Missing on older servers and search hits. Null rules out a video preview.
  asset?: string | null;
  audioFile?: boolean;
  box?: number[];
  crop?: boolean;
}) {
  const { id } = useParams();
  const ref = useRef<HTMLCanvasElement>(null);
  const Overlay = useContext(PosterOverlay);
  const [aspect, setAspect] = useState(0);
  const ready = aspect > 0;
  useLayoutEffect(() => {
    const canvas = ref.current;
    setAspect(0);
    if (!canvas || !id || asset === null) return;
    const controller = new AbortController();
    let decoder: HTMLVideoElement | undefined;
    function release() {
      if (!decoder) return;
      decoder.onloadedmetadata = decoder.onseeked = decoder.onerror = null;
      decoder.removeAttribute("src");
      decoder.load();
      decoder = undefined;
    }
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting || controller.signal.aborted) return;
      observer.disconnect();
      const playback =
        asset === undefined
          ? api<{ asset_id: string }>("/videos/" + video + "/playback", {
              signal: controller.signal,
            })
          : Promise.resolve({ asset_id: asset });
      playback
        .then(({ asset_id }) => {
          if (controller.signal.aborted) return;
          const source = document.createElement("video");
          decoder = source;
          source.muted = true;
          source.playsInline = true;
          source.preload = "metadata";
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
                setAspect(source.videoWidth / source.videoHeight);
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
  }, [api, video, at, id, box, crop, asset]);
  return (
    <div
      className="preview"
      data-audio={audioFile || undefined}
      aria-hidden="true"
    >
      <canvas
        key={asset ?? video}
        ref={ref}
        width={crop ? 128 : 360}
        height={crop ? 128 : 203}
        data-ready={ready}
      />
      {ready && Overlay && !crop && (
        <Overlay api={api} video={video} at={at} aspect={aspect} />
      )}
      {ready ? (
        !crop && <Play size={16} fill="currentColor" />
      ) : (
        <Icon icon={audioFile ? AudioWave01Icon : Film01Icon} size={20} />
      )}
    </div>
  );
}
