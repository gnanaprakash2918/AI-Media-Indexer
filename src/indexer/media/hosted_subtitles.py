"""Select a source-language caption track and normalize it for the existing SRT worker."""

import html
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from indexer.domain.clock import format_elapsed
from indexer.media.subtitles import parse

MAX_SUBTITLE_BYTES = 4 * 1024**2
SubtitleSource = Literal["uploaded", "host", "automatic"]


@dataclass(frozen=True)
class Captions:
    source: SubtitleSource
    language: str
    data: bytes
    matches: bool = True


def tag(value):
    if not isinstance(value, str):
        return ""
    value = value.replace("_", "-").lower().removesuffix("-orig")
    if value in ("und", "mul", "zxx") or not re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*", value):
        return ""
    return value


def candidates(info, requested):
    """Prefer authored captions. Never request a host's machine translation."""
    options = []
    originals = set()
    for field, source in (("subtitles", "host"), ("automatic_captions", "automatic")):
        for key, formats in (info.get(field) or {}).items():
            language = tag(key)
            if not language:
                continue
            original = key.lower().endswith("-orig")
            if original:
                originals.add(language)
            for track in formats or []:
                if not isinstance(track, dict):
                    continue
                ext = track.get("ext")
                if ext not in ("srt", "vtt") or track.get("protocol") not in (
                    None,
                    "http",
                    "https",
                ):
                    continue
                try:
                    query = parse_qs(urlsplit(track.get("url") or "").query)
                except ValueError:
                    continue
                if "tlang" in query:
                    continue
                options.append((language, source, original, track))

    audio = next(
        (
            tag(s.get("language"))
            for s in info.get("requested_formats") or []
            if s.get("acodec") != "none" and tag(s.get("language"))
        ),
        tag(info.get("language")),
    )
    target = audio if requested == "und" else tag(requested)
    if requested == "und" and not target:
        languages = originals or {lang for lang, *_ in options}
        if len(languages) == 1:
            target = next(iter(languages))
    primary = target.split("-")[0]
    ranked = []
    for language, source, original, track in options:
        # A generic request accepts regional variants. An explicit locale
        # accepts its exact tag or the generic language, never another locale.
        matches = language in (target, primary) or (
            target == primary and language.startswith(primary + "-")
        )
        # Keep one original-language alternative if no matching track works.
        # An alternative never suppresses speech recognition by default.
        fallback = 0 if matches else 1 if language == audio or original else 2
        rank = (fallback, source != "host", language != target, not original, track["ext"] != "srt")
        ranked.append((rank, source, language, track, matches))
    for _, source, language, track, matches in sorted(ranked, key=lambda item: item[0]):
        yield source, language.split("-")[0], track, matches


def vtt_cues(data):
    from yt_dlp.webvtt import CueBlock, parse_fragment

    for block in parse_fragment(data):
        if isinstance(block, CueBlock):
            # yt-dlp exposes WebVTT times in 90 kHz ticks.
            yield block.start // 90, block.end // 90, block.text


def timestamp(ms):
    return format_elapsed(Fraction(ms, 1000)).replace(".", ",")


def to_srt(data, ext, automatic):
    if not data or len(data) > MAX_SUBTITLE_BYTES:
        raise ValueError("Invalid caption size")
    rows = vtt_cues(data) if ext == "vtt" else parse(data.decode("utf-8-sig"))
    output = bytearray()
    number = 0
    previous = ""
    last_end = 0
    for start, end, text in rows:
        if not 0 <= start < end <= 86400000:
            raise ValueError("Invalid caption interval")
        # Strip caption markup without deleting text such as "2 < 3 > 1".
        text = html.unescape(re.sub(r"</?(?:[a-zA-Z]|\d\d:)[^<>\n]{0,255}>", "", text))
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            continue
        if "\x00" in text:
            raise ValueError("Invalid caption text")
        # YouTube's rolling captions repeat the previous line on each update.
        if automatic and start <= last_end + 100 and lines[0] == previous:
            lines.pop(0)
        if not lines:
            continue
        previous, last_end = lines[-1], end
        number += 1
        if number > 1:
            output.extend(b"\n")
        output.extend(f"{number}\n{timestamp(start)} --> {timestamp(end)}\n".encode())
        output.extend(("\n".join(lines) + "\n").encode())
        if len(output) > MAX_SUBTITLE_BYTES:
            raise ValueError("Converted captions too large")
    if not output:
        raise ValueError("No captions")
    return bytes(output)
