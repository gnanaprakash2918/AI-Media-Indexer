import { CheckCircle2, Link2 } from "lucide-react";
import type { ImportedVideo } from "./link";

interface Props {
  address: string;
  downloaded?: ImportedVideo;
  active: boolean;
  submit: () => void;
  change: (address: string) => void;
}

export function VideoLinkInput({
  address,
  downloaded,
  active,
  submit,
  change,
}: Props) {
  if (downloaded)
    return (
      <div className="downloaded-video">
        <CheckCircle2 size={23} />
        <div>
          <strong dir="auto">{downloaded.title}</strong>
          <small>
            {Number(downloaded.size_bytes).toLocaleString()} bytes saved locally
          </small>
        </div>
      </div>
    );
  return (
    <form
      className="video-link"
      id="video-link"
      noValidate
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <h2>
        <Link2 size={19} />
        <label htmlFor="video-url">Video URL</label>
      </h2>
      <input
        id="video-url"
        type="url"
        dir="ltr"
        disabled={active}
        autoComplete="off"
        spellCheck={false}
        placeholder="https://www.youtube.com/watch?v=…"
        aria-describedby="video-link-hint"
        value={address}
        onChange={(event) => change(event.target.value)}
      />
      <small id="video-link-hint">
        Paste a public link to one video you have permission to download. Up to
        2 GiB and 24 hours. Playlists and live streams are unsupported.
      </small>
    </form>
  );
}
