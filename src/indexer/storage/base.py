import re
from uuid import uuid4


def new_key(kind="stage"):
    return f"{kind}/{uuid4().hex}"


def validate(key, kind=None):
    if not re.fullmatch("(stage|source|derived)/[0-9a-f]{32}", key) or (
        kind and not key.startswith(kind + "/")
    ):
        raise ValueError("Invalid object key")
    return key


def bounds(start, end, size):
    if not 0 <= start < end <= size:
        raise ValueError("Range outside object")


def check_range(start, end, size, length, header):
    bounds(start, end, size)
    if length != end - start or header != f"bytes {start}-{end - 1}/{size}":
        raise ValueError("Invalid range response")
