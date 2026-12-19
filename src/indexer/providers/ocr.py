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
