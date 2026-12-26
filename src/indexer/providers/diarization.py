def load(path, device):
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(str(path))
    pipeline.to(torch.device(device))
    return pipeline


def turns(pipeline, waveform, sample_rate, session, origin):
    result = pipeline({"waveform": waveform, "sample_rate": sample_rate})
    for span, _, label in result.speaker_diarization.itertracks(yield_label=True):
        yield (
            (session, label),
            origin + round(span.start * sample_rate),
            origin + round(span.end * sample_rate),
        )
