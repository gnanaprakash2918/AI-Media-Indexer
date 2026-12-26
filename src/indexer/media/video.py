"""Decoder settings shared by the worker and isolated local video providers."""


def configure_scan(stream):
    # Sequential passes can tolerate FFmpeg's frame delay. Limit the additional
    # decoded surfaces for large inputs and avoid auto-sizing to every CPU core.
    codec = stream.codec_context
    pixels = codec.width * codec.height
    codec.thread_type = "FRAME"
    if 0 < pixels <= 1920 * 1080:
        codec.thread_count = 4
    elif 0 < pixels <= 3840 * 2160:
        codec.thread_count = 2
    else:
        codec.thread_count = 1
