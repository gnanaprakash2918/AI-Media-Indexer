def transitions(samples):
    """Retain each polarity change. None is a gap, never a negative."""
    previous = None
    last = None
    for time, value in samples:
        if last is not None and time <= last:
            raise ValueError("Frame order")
        if value is not None and value != previous and (previous is not None or value):
            yield last if previous is not None else None, time, bool(value)
        previous = value
        last = time
