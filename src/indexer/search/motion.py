"""Veto simple direction claims contradicted by the three authorized views."""

import base64
import io
import re
from itertools import pairwise

import numpy as np
from PIL import Image

_DIRECTIONS = {
    r"rightwards?|left to right": (1, 1),
    r"leftwards?|right to left": (1, -1),
    r"downwards?|top to bottom": (0, 1),
    r"upwards?|bottom to top": (0, -1),
}


def direction(scene):
    text = " ".join(scene.casefold().replace("-", " ").split())
    if re.search(r"\b(?:not|never|without|instead|camera|pan|pans|panning)\b", text):
        return None
    axes = [axis for phrase, axis in _DIRECTIONS.items() if re.search(rf"\b(?:{phrase})\b", text)]
    return axes[0] if len(axes) == 1 else None


def thumbnail(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as picture:
        picture.thumbnail((192, 192))
        return np.asarray(picture.convert("RGB"), dtype=np.int16)


def contradicts(scene, images):
    """For a single translation, the region of change should travel with the subject.

    This check cannot identify a moving object or certify a match. Leave ambiguous
    or widespread changes to the visual verifier. Never infer motion from a cut
    followed by two effectively identical views.
    """
    requested = direction(scene)
    if not requested:
        return False
    axis, sign = requested
    views = [thumbnail(image) for image in images]
    if len(views) != 3 or len({v.shape for v in views}) != 1:
        return True
    regions = [np.max(np.abs(a - b), axis=2) >= 32 for a, b in pairwise(views)]
    if min(mask.mean() for mask in regions) < 0.001:
        return True
    if max(mask.mean() for mask in regions) > 0.25:
        return False
    # The center of the changing pixels spans the old and new positions.
    # Compare consecutive centers, normalized by the image dimensions.
    centers = [np.array(mask.nonzero()).mean(axis=1) / mask.shape for mask in regions]
    shift = centers[1] - centers[0]
    return bool(sign * shift[axis] < -0.025 and abs(shift[axis]) > abs(shift[1 - axis]))
