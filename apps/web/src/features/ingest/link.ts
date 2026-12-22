import { post, RequestError, type Client } from "../../api/client";
import type { components } from "../../api/generated";

export type ImportedVideo = components["schemas"]["ImportedVideo"];

const errors: Record<number, string> = {
  401: "Sign in again to download the video.",
  403: "Only the local owner can import video links.",
  404: "Link imports are unavailable. Check the API and reload.",
  409: "Check Unfinished imports before starting a new download.",
  413: "Choose a video up to 2 GiB and subtitles up to 4 MiB.",
  422: "Use a public link to one recorded video. Check that it plays without signing in, or upload the file.",
  429: "Another video is downloading. Try again when it finishes.",
  503: "Check local storage, FFmpeg and the API before retrying.",
  504: "The download timed out. Retry or upload the file.",
};

export async function downloadVideo(
  api: Client,
  address: string,
  language: string,
  subtitle: File | undefined,
  key: string,
  signal: AbortSignal,
) {
  const url = address.trim();
  const parsed = URL.parse(url);
  if (
    !parsed ||
    !["https:", "http:"].includes(parsed.protocol) ||
    parsed.username ||
    parsed.password ||
    /[\s\\]/.test(url)
  )
    throw Error(
      "Paste a public HTTP or HTTPS video URL without login details.",
    );

  const body: components["schemas"]["VideoLink"] = { url, language };
  if (subtitle) {
    if (!subtitle.size || subtitle.size > 4 * 1024 ** 2)
      throw Error("Choose a nonempty SRT file up to 4 MiB.");
    try {
      body.subtitle = new TextDecoder("utf-8", { fatal: true }).decode(
        await subtitle.arrayBuffer(),
      );
    } catch {
      throw Error("Choose a readable UTF-8 SRT file.");
    }
  }
  signal.throwIfAborted();
  try {
    return await api<ImportedVideo>("/uploads/link", {
      ...post(body, key),
      signal,
    });
  } catch (error) {
    if (error instanceof RequestError && errors[error.status])
      throw Error(errors[error.status]);
    throw Error(
      "The download was interrupted. Retry with the same link or check Unfinished imports.",
    );
  }
}
