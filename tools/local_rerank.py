"""Bounded local query/passage cross-encoding in the existing encoder process."""

from itertools import batched

import numpy as np


class MiniLM:
    def __init__(self, root):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.log_severity_level = 3
        self.model = ort.InferenceSession(
            str(root / "onnx/model_quint8_avx2.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def score(self, query, passages):
        if (
            not 1 <= len(passages) <= 20
            or not 0 < len(query) <= 420
            or any(not 0 < len(text) <= 1024 for text in passages)
        ):
            raise ValueError("Invalid rerank batch")
        scores: list[float] = []
        # Keep quadratic attention memory bounded even with very long cues.
        for batch in batched(passages, 4):
            pairs = self.tokenizer.encode_batch([(query, text) for text in batch])
            inputs = {
                "input_ids": np.asarray([p.ids for p in pairs], dtype=np.int64),
                "token_type_ids": np.asarray([p.type_ids for p in pairs], dtype=np.int64),
                "attention_mask": np.asarray([p.attention_mask for p in pairs], dtype=np.int64),
            }
            logits = self.model.run(None, inputs)[0]
            if logits.shape != (len(batch), 1) or not np.isfinite(logits).all():
                raise ValueError("Invalid rerank output")
            scores.extend(logits[:, 0].tolist())
        return scores
