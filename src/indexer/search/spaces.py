from unicodedata import normalize as unicode_normalize

import numpy as np
import regex


def normalize(text):
    chars = []
    spans = []
    for match in regex.finditer(r"\X", text):
        folded = unicode_normalize("NFC", match.group()).casefold()
        chars.append(folded)
        spans.extend([match.span()] * len(folded))
    return "".join(chars), spans


def vector(values, dim):
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (dim,) or not np.isfinite(array).all():
        raise ValueError("Incompatible embedding")
    return array


def project(payloads, encode, dimension):
    """Reuse only within one bounded batch for one model, scope and language."""
    cache = {}
    for index, payload in enumerate(payloads):
        if payload not in cache:
            cache[payload] = vector(encode(payload), dimension)
        yield index, cache[payload]
