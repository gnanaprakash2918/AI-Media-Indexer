"""One public recording per import. Run yt-dlp in a disposable child process."""

import asyncio
import ipaddress
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from indexer.media.hosted_subtitles import MAX_SUBTITLE_BYTES, Captions, candidates, to_srt
from indexer.media.subtitles import parse

MAX_BYTES = 2 * 1024**3
TIMEOUT = 1800


class TooLarge(ValueError):
    pass


def public(address):
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return public(ip.ipv4_mapped)
        # Exclude transition/tunnelling and translation ranges.
        if ip not in ipaddress.ip_network("2000::/3") or ip.sixtofour or ip.teredo:
            return False
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def validate_url(url: str):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (
        parsed.scheme not in ("http", "https")
        or not host
        or parsed.username is not None
        or parsed.port not in (None, 80, 443)
        or "\\" in url
        or "%" in host
        or any(c.isspace() or not c.isprintable() for c in url)
        or "__youtubedl_smuggle" in url
    ):
        raise ValueError("Invalid video URL")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        host = host.rstrip(".")
        if "." not in host or host.endswith((".localhost", ".local", ".internal")):
            raise ValueError("Invalid host") from None
    else:
        if not public(ip):
            raise ValueError("Private address")


def guard(event, args):
    # Installed ONLY in the child. Check the actual numeric connection after DNS,
    # including redirects, embedded players, CDNs, manifests and every fragment.
    if event == "socket.connect":
        target = args[1]
        if isinstance(target, tuple) and target[1] in (80, 443):
            try:
                if public(target[0]):
                    return
            except ValueError:
                pass
        raise PermissionError("Non-public destination")
    if event == "subprocess.Popen":
        # Permit only yt-dlp's Node runtime check and sandboxed EJS invocation.
        # In particular, never let an external downloader follow URLs outside Python.
        node = os.environ.get("INDEXER_NODE")
        if node:
            for flags in (
                ["--version"],
                ["--permission", "-"],
                ["--experimental-permission", "--no-warnings=ExperimentalWarning", "-"],
            ):
                cmd = [node, *flags]
                if args[0] in (None, node) and args[1] in (cmd, subprocess.list2cmdline(cmd)):
                    return
        raise PermissionError("External downloader disabled")


def find_captions(ydl, info, language):
    from yt_dlp.networking import Request
    from yt_dlp.networking.exceptions import RequestError
    from yt_dlp.webvtt import ParseError

    visited: set[str] = set()
    for source, selected, track, matches in candidates(info, language):
        try:
            inline = track.get("data")
            if inline is not None:
                data = inline.encode("utf-8") if isinstance(inline, str) else inline
                if not isinstance(data, bytes):
                    continue
            else:
                address = track.get("url") or ""
                validate_url(address)
                if address in visited or len(visited) >= 4:
                    continue
                visited.add(address)
                headers = track.get("http_headers") or info.get("http_headers") or {}
                request = Request(
                    address,
                    headers={
                        k: v
                        for k, v in headers.items()
                        if k.lower() in ("user-agent", "referer", "origin", "accept-language")
                    },
                    extensions={"timeout": 8},
                )
                # Use the same guarded Python transport as the media download.
                with ydl.urlopen(request) as response:
                    data = response.read(MAX_SUBTITLE_BYTES + 1)
            return Captions(
                source, selected, to_srt(data, track["ext"], source == "automatic"), matches
            )
        except (ValueError, OSError, RequestError, ParseError, OverflowError):
            # A missing or malformed optional track must not lose the video.
            continue
    return None


def read_captions(folder, duration_ms):
    """Validate against the final media clock before bypassing transcription."""
    path = folder / "captions.srt"
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_SUBTITLE_BYTES:
        return None
    try:
        data = path.read_bytes()
        source, language, matched = (folder / "captions.meta").read_text(encoding="ascii").split()
        if source not in ("host", "automatic"):
            return None
        if any(end > duration_ms for _, end, _ in parse(data.decode())):
            return None
        return Captions(source, language, data, matched == "1")
    except (OSError, ValueError):
        return None


def fetch(url: str, folder: Path, language: str | None = "und") -> str:
    from yt_dlp import YoutubeDL

    class PublicVideo(YoutubeDL):
        def build_request_director(self, handlers, preferences=None):
            # Native curl transports do not use Python socket audit events.
            safe = [h for h in handlers if h.RH_KEY in ("Requests", "Urllib")]
            return super().build_request_director(safe, preferences)

        def process_ie_result(self, ie_result, *args, **kwargs):
            if ie_result.get("_type") in ("playlist", "multi_video"):
                raise ValueError("Expected one video")
            return super().process_ie_result(ie_result, *args, **kwargs)

    used = 0

    def check(progress):
        if (
            used + max(progress.get("downloaded_bytes") or 0, progress.get("total_bytes") or 0)
            > MAX_BYTES
        ):
            raise TooLarge

    node = os.environ.get("INDEXER_NODE")
    options = {
        "js_runtimes": {"node": {"path": node}} if node else {},
        "noplaylist": True,
        "writesubtitles": language is not None,
        "writeautomaticsub": language is not None,
        "extractor_args": {"youtube": {"skip": ["translated_subs"]}},
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
        "cachedir": False,
        "proxy": "",
        "socket_timeout": 20,
        "retries": 2,
        "fragment_retries": 2,
        "skip_unavailable_fragments": False,
        "external_downloader": "native",
        "check_formats": False,
        "format": "bv+ba/b/bv",
        "format_sort": ["res:1080", "vcodec:h264"],
        "progress_hooks": [check],
    }
    with PublicVideo(options) as ydl:
        info = ydl.extract_info(url, download=False)
        if (
            not info
            or info.get("_type", "video") != "video"
            or info.get("is_live")
            or info.get("live_status") in ("is_live", "is_upcoming", "post_live")
            or (info.get("duration") or 0) > 86400
        ):
            raise ValueError("Expected a recording")
        streams = info.get("requested_formats") or [info]
        if sum(s.get("filesize") or 0 for s in streams) > MAX_BYTES:
            raise TooLarge
        for name, stream in zip(("video", "audio"), streams):
            if stream.get("protocol") not in (
                "http",
                "https",
                "http_dash_segments",
                "m3u8",
                "m3u8_native",
            ) or stream.get("has_drm"):
                raise ValueError("Unsupported format")
            validate_url(stream["url"])
            target = folder / name
            done, _ = ydl.dl(str(target), stream)
            if not done or not target.is_file():
                raise ValueError("Download failed")
            used += target.stat().st_size
            if used > MAX_BYTES:
                raise TooLarge
        if language and (side := find_captions(ydl, info, language)):
            (folder / "captions.meta").write_text(
                f"{side.source} {side.language} {int(side.matches)}", encoding="ascii"
            )
            (folder / "captions.srt").write_bytes(side.data)
        # The generic extractor can derive a title from a signed path or URL.
        title = info.get("title") or ""
        if info.get("direct") or "://" in title or not title.strip():
            return "Hosted video"
        return " ".join(title.split())[:255]


def remux(folder: Path) -> Path:
    """Only local inputs, even if a server returns a playlist disguised as video."""
    target = folder / "recording.mkv"
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-n"]
    split = (folder / "audio").exists()
    for name in ("video", "audio") if split else ("video",):
        command.extend(
            [
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                "mov,matroska,mpegts,aac,mp3,flv,ogg,avi",
                "-i",
                str(folder / name),
            ]
        )
    subprocess.run(
        [
            *command,
            "-map",
            "0:V:0",
            "-map",
            "1:a:0" if split else "0:a:0?",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-c",
            "copy",
            str(target),
        ],
        check=True,
        timeout=180,
        stderr=subprocess.DEVNULL,
    )
    if target.stat().st_size > MAX_BYTES:
        raise TooLarge
    return target


async def download(
    url: str, folder: Path, disconnected, *, language: str | None = "und"
) -> tuple[Path, str]:
    validate_url(url)
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    env["YTDLP_NO_PLUGINS"] = "1"
    if node := shutil.which("node"):
        env["INDEXER_NODE"] = node
    # Never put the URL on a command line or forward extractor diagnostics.
    with await asyncio.to_thread(
        subprocess.Popen,
        [sys.executable, "-I", "-m", "indexer.media.hosted"],
        cwd=folder,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as child:
        payload = json.dumps({"url": url, "language": language}).encode()
        finished = asyncio.create_task(asyncio.to_thread(child.communicate, payload))
        try:
            async with asyncio.timeout(TIMEOUT):
                while not finished.done():
                    if await disconnected():
                        raise ConnectionAbortedError
                    await asyncio.wait([finished], timeout=0.4)
                await finished
        finally:
            if child.poll() is None:
                child.kill()
            await finished
        if child.returncode == 2:
            raise TooLarge
        if child.returncode:
            raise ValueError("Video unavailable")
    title = (folder / "title").read_text(encoding="utf-8")
    return await asyncio.to_thread(remux, folder), title


if __name__ == "__main__":
    sys.addaudithook(guard)
    try:
        payload = json.load(sys.stdin.buffer)
        title = fetch(payload["url"], Path.cwd(), payload["language"])
        Path("title").write_text(title, encoding="utf-8")
    except TooLarge:
        raise SystemExit(2) from None
