def source_point(point, rotation):
    x, y = point
    if rotation not in (0, 90, 180, 270) or not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError
    return {0: (x, y), 90: (y, 1 - x), 180: (1 - x, 1 - y), 270: (1 - y, x)}[rotation]


def changed(previous, current):
    return previous != current


def recognizer(detector_dir, recognition_dir):
    from paddleocr import PaddleOCR

    return PaddleOCR(
        text_detection_model_dir=str(detector_dir),
        text_recognition_model_dir=str(recognition_dir),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


MODEL_HASHES = {
    "ch_PP-OCRv4_det_infer.onnx": "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
    "ch_PP-OCRv4_rec_infer.onnx": "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
    "ch_ppocr_mobile_v2.0_cls_infer.onnx": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
}


def screen_spans(samples, start, end):
    """Associate identical lines only across consecutive observed samples."""
    import unicodedata

    rows: list[dict] = []
    active: dict[str, list] = {}
    last = -1
    clock = None
    for pts, ticks, num, den, rotation, lines in samples:
        if (
            any(type(v) is not int for v in (pts, ticks, num, den, rotation))
            or min(ticks, num, den) <= 0
            or rotation not in (0, 90, 180, 270)
            or (clock and clock != (num, den))
        ):
            raise ValueError("Invalid screen text timestamp")
        clock = (num, den)
        # Use the same timestamp bucket as the visual encoder for exact joins.
        a = pts * num * 1000 // den
        b = min(end, max(a + 1, (pts + ticks) * num * 1000 // den))
        if not start <= a < b <= end or a <= last:
            raise ValueError("Invalid screen text interval")
        if a - last > 600:
            active = {}
        last = a
        following: dict[str, list] = {}
        for polygon, raw, score in lines:
            if (
                len(polygon) != 4
                or not isinstance(raw, str)
                or not 0 < len(raw) <= 512
                or not raw.strip()
                or "\x00" in raw
                or not 0.65 <= score <= 1
            ):
                raise ValueError("Invalid screen text")
            source = [source_point(point, rotation) for point in polygon]
            xs, ys = zip(*polygon, strict=True)
            box = [min(xs), min(ys), max(xs), max(ys)]
            if box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError("Invalid screen polygon")
            label = unicodedata.normalize("NFKC", raw).strip()
            prior = active.get(label, [])
            row = next(
                (
                    r
                    for r in prior
                    if max(
                        abs(p - q)
                        for p, q in zip(r["detections"][-1]["box"]["xyxy"], box, strict=True)
                    )
                    <= 0.08
                ),
                None,
            )
            if row is None:
                row = {
                    "key": f"{start}/{len(rows)}",
                    "label": label,
                    "start_ms": a,
                    "start_pts": pts,
                    "time_base": f"{num}/{den}",
                    "uncertain": False,
                    "detections": [],
                }
                rows.append(row)
            else:
                prior.remove(row)
            row.update(end_ms=b, end_pts=pts + ticks)
            row["detections"].append(
                {
                    "pts": pts,
                    "score": score,
                    "class": "ocr",
                    "status": "observed",
                    "box": {
                        "xyxy": box,
                        "source_polygon": source,
                        "tb": [num, den],
                        "raw": raw,
                        "language": "und",
                    },
                }
            )
            following.setdefault(label, []).append(row)
        active = following
    return rows
