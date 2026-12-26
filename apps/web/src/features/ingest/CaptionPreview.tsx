import { useEffect, useState } from "react";
import { Captions } from "lucide-react";
import type { Client } from "../../api/client";
import type { components } from "../../api/generated";
import { formatElapsed } from "../review/clock";
import { languageName } from "../review/language";
import type { ImportedVideo } from "./link";

type Sample = components["schemas"]["SourceCaptions"];

export function useCaptionPreview(api: Client, video: string) {
  const [attempt, retry] = useState(0);
  const [result, setResult] = useState<{
    video: string;
    api: Client;
    sample?: Sample;
    whisper?: boolean;
  }>();
  useEffect(() => {
    setResult(undefined);
    if (!video) return;
    const ac = new AbortController();
    api<Sample>("/videos/" + video + "/source-captions", { signal: ac.signal })
      .then((sample) => {
        if (ac.signal.aborted) return;
        if (!sample.preview || !sample.items.length)
          throw new Error("Missing sample");
        setResult({
          video,
          api,
          sample,
          whisper: sample.has_audio && sample.prefer_whisper,
        });
      })
      .catch(() => {
        if (!ac.signal.aborted) setResult({ video, api });
      });
    return () => ac.abort();
  }, [api, video, attempt]);
  const current =
    result?.video === video && result.api === api ? result : undefined;
  return {
    loading: !current,
    sample: current?.sample,
    whisper: current?.whisper,
    choose: (whisper: boolean) =>
      setResult((previous) => previous && { ...previous, whisper }),
    retry: () => retry((value) => value + 1),
  };
}

export function CaptionPreview({
  preview,
  source,
  speech,
  disabled,
}: {
  preview: ReturnType<typeof useCaptionPreview>;
  source: ImportedVideo["subtitle_source"];
  speech: boolean;
  disabled: boolean;
}) {
  const { sample, whisper, choose } = preview;
  if (preview.loading) return <p role="status">Loading caption preview…</p>;
  if (!sample)
    return (
      <div>
        <p role="alert">Couldn’t read the caption preview.</p>
        <button onClick={preview.retry}>Retry preview</button>
      </div>
    );
  const label =
    source === "automatic"
      ? "Automatic captions"
      : source === "host"
        ? "Site subtitles"
        : source === "uploaded"
          ? "Uploaded SRT"
          : "Original subtitles";
  return (
    <section className="caption-preview" aria-label="Caption preview">
      <h2>
        <Captions size={19} />
        Caption preview
      </h2>
      <strong>
        {label} · {languageName(sample.language)}
      </strong>
      <ol aria-label="Sample captions" tabIndex={0}>
        {sample.items.map((cue) => (
          <li key={cue.id}>
            <time>{formatElapsed(cue.start_ms)}</time>
            <span dir="auto" lang={cue.language}>
              {cue.text}
            </span>
          </li>
        ))}
      </ol>
      {sample.prefer_whisper && (
        <p>
          The caption language could not be matched to the source language.
          Check the sample before indexing.
        </p>
      )}
      <fieldset disabled={disabled}>
        <legend>Transcript for search</legend>
        <label>
          <input
            type="radio"
            name="transcript"
            checked={!whisper}
            onChange={() => choose(false)}
          />
          Use these captions
        </label>
        <label>
          <input
            type="radio"
            name="transcript"
            disabled={!sample.has_audio || !speech}
            checked={!!whisper}
            onChange={() => choose(true)}
          />
          Use Whisper
        </label>
      </fieldset>
      {!sample.has_audio ? (
        <p>This recording has no audio to transcribe.</p>
      ) : !speech ? (
        <p>
          Whisper is unavailable. Choose the captions to continue or install
          local speech recognition and retry.
        </p>
      ) : null}
    </section>
  );
}
