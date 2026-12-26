"""Optional worker imports. Load from operator-provisioned model directories."""

from indexer.search.spaces import vector

from .registry import Manifest


def bge(path, device):
    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel(str(path), devices=[device], use_fp16=False)

    def encode(texts):
        result = model.encode(
            texts, return_dense=True, return_sparse=True, return_colbert_vecs=False
        )
        return list(zip(result["dense_vecs"], result["lexical_weights"], strict=True))

    return encode


def paired(path, manifest: Manifest, device):
    import torch
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(str(path), local_files_only=True).to(device).eval()
    processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)

    @torch.inference_mode()
    def encode(channel, values):
        if not 0 < len(values) <= manifest.batch_cap:
            raise ValueError
        if channel == "image":
            batch = processor(images=values, return_tensors="pt")
            tower = model.get_image_features
        elif channel == "sound":
            batch = processor(
                audio=values, sampling_rate=manifest.sample_rate, return_tensors="pt", padding=True
            )
            tower = model.get_audio_features
        elif channel == "text":
            batch = processor(text=values, padding="max_length", return_tensors="pt")
            tower = model.get_text_features
        else:
            raise ValueError
        result = tower(**batch.to(device))
        features = getattr(result, "pooler_output", result).float().cpu().numpy()
        return [vector(row, manifest.dimensions) for row in features]

    return encode
