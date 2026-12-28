"""Explicit installer and offline inference worker for short video windows."""

import argparse
import base64
import hashlib
import io
import json
import os
import sys
from pathlib import Path

MODELS = json.loads(Path("profiles/clip_models.json").read_bytes())


def root(key):
    return Path(".local/models/clips") / key / MODELS[key]["revision"]


def digest(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    if len(spec["oid"]) == 64:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1(b"blob " + str(spec["size"]).encode() + b"\0", usedforsecurity=False)
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest() == spec["oid"]


def verify(key, install=False):
    model = MODELS[key]
    for name, spec in model["files"].items():
        path = root(key) / name
        if digest(path, spec):
            continue
        if not install:
            raise ValueError(f"Missing or invalid {key} asset {name}")
        from urllib.request import urlopen

        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(path.suffix + ".download")
        url = f"https://huggingface.co/{model['model']}/resolve/{model['revision']}/{name}"
        with urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            while block := response.read(1024**2):
                out.write(block)
        if not digest(tmp, spec):
            raise ValueError("Unverified clip model asset")
        tmp.replace(path)


def load(key):
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false"
    )
    verify(key)
    import torch
    from transformers import AutoModel, AutoProcessor

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    local = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(root(key), **local)
    processor.tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModel.from_pretrained(root(key), **local, use_safetensors=True, dtype=dtype)
    return processor, model.eval().to("cuda")


def picture(value):
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(value, validate=True)))
    if max(image.size) > 640:
        raise ValueError("Oversized sample")
    return image.convert("RGB")


def pixels(clip):
    import numpy as np

    if len(clip) != 4:
        raise ValueError("Four samples required")
    return np.stack([np.asarray(picture(value)) for value in clip])


def qwen_prompt(proc, key, question, video, *, context=None, ordered=False):
    system = "Represent the user's input."
    content = []
    if key == "rerank":
        system = (
            "Judge whether the Document meets the requirements based on the Query and the "
            'Instruct provided. Note that the answer can only be "yes" or "no".'
        )
        instruction = (
            "Retrieve videos matching the entire visual description."
            if video
            else "Retrieve moments that satisfy the query. Match visible details in the image, "
            "spoken words in the caption and sounds in audio labels."
        )
        if ordered:
            instruction = (
                "Determine whether the requested action unfolds in the correct temporal order. "
                "Compare the initial and final state and the transitions between them. "
                "A reversed action is not a match."
            )
        content.append(
            {
                "type": "text",
                "text": "<Instruct>: " + instruction + "\n<Query>: " + question + "\n<Document>:",
            }
        )
    elif question:
        system = "Given a video search query, retrieve videos that match the query."
        content.append({"type": "text", "text": question})
    if ordered:
        # Refer to relative times in this observation only. The API owns
        # the actual media timestamps and the indexed playback anchor.
        for i in range(4):
            content.append({"type": "text", "text": f"\nTime {i} s: "})
            content.append({"type": "image"})
    elif video:
        content.append({"type": "video"})
    if context is not None:
        content.append({"type": "image"})
        if context:
            if not isinstance(context, dict) or set(context) - {
                "caption",
                "object",
                "sound",
                "ocr",
            }:
                raise ValueError("Invalid context")
            if any(not isinstance(v, str) or len(v) > 420 for v in context.values()):
                raise ValueError("Invalid field")
            # Evidence stays in a single user turn, including text resembling chat tokens.
            text = (
                json.dumps(context, ensure_ascii=False)
                .replace("<", "\\u003c")
                .replace(">", "\\u003e")
            )
            content.append({"type": "text", "text": "\n" + text})
    return proc.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def predict(key, processor, model, request):
    import torch
    from torch.nn.functional import normalize

    clips = request.get("clips", [])
    images = request.get("images", [])
    texts = request.get("queries", [])
    rerank = key == "rerank"
    ordered = request.get("ordered", False)
    if ordered and (not rerank or not clips or any(len(clip) != 4 for clip in clips)):
        raise ValueError("Ordered comparison requires four sampled frames per candidate")
    if images and (clips or not rerank):
        raise ValueError("Images require the reranker")
    if (rerank and (not (clips or images) or len(texts) != 1)) or (
        not rerank and bool(clips) == bool(texts)
    ):
        raise ValueError("Invalid mode")
    n = len(clips) or len(images) or len(texts)
    if not 0 < n <= 4 or any(not q.strip() or len(q) > 420 for q in texts):
        raise ValueError("Invalid batch")
    texts = [q.replace("<|", "‹|").replace("|>", "|›") for q in texts]
    extra = {}
    if ordered:
        # Preserve a separate image representation for every sample. Keep
        # the original video processor for the independent clip index.
        extra = {"images": [picture(value) for clip in clips for value in clip]}
    elif clips:
        extra = {"videos": [pixels(c) for c in clips], "do_sample_frames": False}
    if images:
        contexts = request.get("contexts", [{}] * n)
        if len(contexts) != n or not all(isinstance(c, dict) for c in contexts):
            raise ValueError("Missing context")
        prompts = [qwen_prompt(processor, key, texts[0], False, context=c) for c in contexts]
        extra["images"] = [picture(value) for value in images]
    elif key == "gemma":
        prompts = (
            ["<|video|>"] * n if clips else ["task: search result | query: " + q for q in texts]
        )
    else:
        if clips and not ordered:
            extra["video_metadata"] = [
                {"fps": 1.0, "total_num_frames": 4, "frames_indices": list(range(4))} for _ in clips
            ]
        prompts = [
            qwen_prompt(processor, key, q, bool(clips), ordered=ordered)
            for q in ([texts[0]] * n if rerank else [""] * n if clips else texts)
        ]
    data = processor(text=prompts, padding=True, return_tensors="pt", **extra).to(model.device)
    if data.input_ids.size(1) > 3072:
        raise ValueError("Clip context too large")
    with torch.inference_mode():
        hidden = model(**data).last_hidden_state.float()
        if rerank:
            ids = processor.tokenizer.convert_tokens_to_ids(["yes", "no"])
            if ids != [9693, 2152]:
                raise ValueError("Wrong reranker tokenizer")
            yes, no = model.get_input_embeddings().weight[ids].float()
            scores = torch.sigmoid(hidden[:, -1] @ (yes - no))
            return {"scores": scores.tolist()}
        if key == "gemma":
            mask = data.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
        else:
            # Qwen supports Matryoshka truncation. Normalize after selecting the prefix.
            pooled = hidden[:, -1, :768]
        encoded = normalize(pooled, dim=-1).cpu().numpy().astype("<f4")
        return {"vectors": base64.b64encode(encoded.tobytes()).decode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["install", "check", "serve"])
    parser.add_argument("key", choices=sorted(MODELS))
    args = parser.parse_args()
    if args.command != "serve":
        verify(args.key, args.command == "install")
        print(args.key, "assets verified")
        return
    worker = None
    for line in sys.stdin.buffer:
        if worker is None:
            worker = load(args.key)
        result = predict(args.key, *worker, json.loads(line))
        del line
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
