import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def make(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    movie = out / "lantern.mp4"
    subtitles = out / "lantern.srt"
    if movie.exists() or subtitles.exists():
        raise FileExistsError
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=25:d=4",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=25:d=10",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
        timeout=30,
    )
    with subtitles.open("xb") as out_file:
        out_file.write(b"1\n00:00:04,000 --> 00:00:05,300\nBlue Lantern\n\n")
    with (out / "manifest.json").open("x") as manifest:
        json.dump(
            {
                path.suffix: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [movie, subtitles]
            },
            manifest,
        )
    return movie, subtitles


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    make(parser.parse_args().out)
