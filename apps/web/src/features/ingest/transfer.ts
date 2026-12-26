import { post, RequestError, type Client } from "../../api/client";

interface Transfer {
  id: string;
  received_parts: Record<string, string>;
  part_bytes: number;
  size_bytes: string;
  state: string;
  language: string;
}

const delays = [500, 1500, 3000, 6000];

// Keep a tab-local copy even when a later quota error prevents persisting the handle.
const handles = new Map<string, string | null>();
let unavailable = false;

export function readTransfer(key: string) {
  if (handles.has(key)) return handles.get(key) ?? null;
  try {
    return sessionStorage.getItem(key);
  } catch {
    unavailable = true;
    return null;
  }
}

export function checkResumeStorage() {
  try {
    const probe = "upload-check/" + crypto.randomUUID();
    sessionStorage.setItem(probe, "1");
    sessionStorage.removeItem(probe);
  } catch {
    unavailable = true;
  }
  return !unavailable;
}

export function volatileTransfers() {
  return unavailable;
}

function remember(key: string, value: string) {
  handles.set(key, value);
  try {
    sessionStorage.setItem(key, value);
    return true;
  } catch {
    unavailable = true;
    return false;
  }
}

function forget(key: string) {
  try {
    sessionStorage.removeItem(key);
    handles.delete(key);
  } catch {
    unavailable = true;
    handles.set(key, null);
  }
}

export function clearTransfer(key: string) {
  forget(key + "language");
  for (const kind of ["media", "subtitle"]) {
    forget(key + kind);
    forget(key + kind + "/start");
  }
}

export function hasTransfer(key: string) {
  return !!(readTransfer(key + "media") || readTransfer(key + "media/start"));
}

export class TransferPaused extends Error {
  constructor() {
    super("Transfer paused.");
  }
}

export async function transferRecording(
  api: Client,
  media: File,
  subtitle: File | undefined,
  language: string,
  key: string,
  paused: { current: boolean },
  setProgress: (n: number) => void,
  setStatus: (msg: string) => void,
) {
  let count = 0;
  function checkPaused() {
    if (paused.current) throw new TransferPaused();
  }

  // Retry only the upload protocol. Never replay approvals or other writes.
  // Construct the request once so its key and verified bytes cannot change.
  async function request<T>(
    stage: string,
    path: string,
    options?: RequestInit,
  ) {
    for (let attempt = 0; ; attempt++) {
      checkPaused();
      try {
        const result = await api<T>(path, options);
        if (attempt) setStatus(stage);
        return result;
      } catch (error) {
        checkPaused();
        if (error instanceof RequestError && error.status === 404)
          throw Error(
            "This upload expired or is no longer accessible. Check Unfinished imports before cancelling and starting again.",
          );
        if (error instanceof RequestError && error.status === 409)
          throw Error(
            "The saved upload does not match. Reselect the original files or cancel this transfer.",
          );
        const transient =
          error instanceof TypeError ||
          (error instanceof RequestError &&
            [408, 429, 500, 502, 503, 504].includes(error.status));
        if (!transient) throw error;
        const delay = delays[attempt];
        if (delay == null)
          throw Error(
            "The local API stopped responding. Check the API and retry with the same files. Confirmed parts will be reused.",
          );
        setStatus(
          stage +
            " · Reconnecting (retry " +
            (attempt + 1) +
            " of " +
            delays.length +
            ")",
        );
        for (let remaining = delay; remaining > 0; remaining -= 250) {
          await new Promise((resolve) => setTimeout(resolve, 250));
          checkPaused();
        }
      }
    }
  }

  async function transfer(
    file: File,
    kind: "media" | "subtitle",
    parent?: string,
  ) {
    const saved = readTransfer(key + kind);
    const start = key + kind + "/start";
    const stage =
      kind === "media" ? "Transferring media" : "Transferring subtitles";
    setStatus(stage);
    let row: Transfer;
    if (saved) {
      row = await request<Transfer>(stage, "/uploads/" + saved);
    } else {
      const token = readTransfer(start) ?? crypto.randomUUID();
      remember(key + "language", language);
      remember(start, token);
      row = await request<Transfer>(
        stage,
        "/uploads",
        post(
          {
            display_name: file.name,
            size_bytes: file.size,
            media_kind: kind,
            source_binding: parent,
            language,
          },
          token,
        ),
      );
      // On quota failure the durable creation token can recover the same row after reload.
      if (remember(key + kind, row.id)) forget(start);
    }
    if (row.language !== language)
      throw Error(
        "This upload has a different source language. Cancel this transfer to change it.",
      );
    const digests: string[] = [];
    if (row.state === "cancelled" || Number(row.size_bytes) !== file.size)
      throw Error("Reselect the original files or cancel the transfer.");
    for (let offset = 0; offset < file.size; offset += row.part_bytes) {
      checkPaused();
      // Send exactly the bytes that were hashed. Passing a file-backed slice
      // to fetch can reopen a changed or locked file after the first read.
      const bytes = await file
        .slice(offset, offset + row.part_bytes)
        .arrayBuffer()
        .catch(() => {
          throw Error(
            "This file is no longer readable. Make it available locally and select it again.",
          );
        });
      const hash = await crypto.subtle.digest("SHA-256", bytes);
      const digest = Array.from(new Uint8Array(hash), (b) =>
        b.toString(16).padStart(2, "0"),
      ).join("");
      const n = digests.length;
      const previous = row.received_parts[n];
      if (previous && previous !== digest)
        throw Error(
          "File contents changed. Cancel this transfer to start again.",
        );
      if (!previous)
        await request(stage, "/uploads/" + row.id + "/parts/" + n, {
          method: "PUT",
          body: bytes,
          headers: {
            Digest: digest,
            "Content-Range":
              "bytes " +
              offset +
              "-" +
              (offset + bytes.byteLength - 1) +
              "/" +
              file.size,
          },
        });
      digests.push(digest);
      count += bytes.byteLength;
      setProgress(count);
    }
    return { id: row.id, digests };
  }
  if (
    !subtitle &&
    hasTransfer(key) &&
    (readTransfer(key + "subtitle") || readTransfer(key + "subtitle/start"))
  )
    throw Error("Reselect the original SRT file to resume this upload.");
  const movie = await transfer(media, "media");
  const sidecars: string[] = [];
  if (subtitle) {
    const text = await transfer(subtitle, "subtitle", movie.id);
    await request(
      "Transferring subtitles",
      "/uploads/" + text.id + "/complete",
      post({ digests: text.digests }),
    );
    sidecars.push(text.id);
  }
  const checking = "Checking the recording";
  setStatus(checking);
  const result = await request<{ video_id: string }>(
    checking,
    "/uploads/" + movie.id + "/complete",
    post({ digests: movie.digests, sidecar_ids: sidecars }),
  );
  clearTransfer(key);
  return result.video_id;
}
