"""Explicit installer and private, one-question vision/language worker."""

import base64
import hashlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(".local/models/qwen3-vl-2b")
MANIFEST = json.loads(Path("profiles/rag.json").read_bytes())


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def verify(install=False):
    if install:
        ROOT.mkdir(exist_ok=True, parents=True)
    for name, digest in MANIFEST["files"].items():
        path = ROOT / name
        if valid(path, digest):
            continue
        if not install:
            raise ValueError("Unverified local RAG asset")
        import shutil
        from urllib.request import urlopen

        url = f"https://huggingface.co/{MANIFEST['model']}/resolve/{MANIFEST['revision']}/{name}"
        temp = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=120) as source, temp.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024**2)
        if not valid(temp, digest):
            raise ValueError("Invalid local RAG download")
        temp.replace(path)


def load():
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false"
    )
    verify()
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 5050 * 1024**2:
        raise RuntimeError("Insufficient local inference memory")
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(ROOT, local_files_only=True, trust_remote_code=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            ROOT, dtype=dtype, local_files_only=True, use_safetensors=True, trust_remote_code=False
        )
        .eval()
        .to("cuda")
    )
    return processor, model


def generate(processor, model, request):
    import torch
    from PIL import Image

    content = []
    for entry in request["evidence"]:
        label = entry["id"]
        text = f"Evidence {label} ({entry['channel']})"
        if entry.get("text"):
            text += " " + json.dumps(entry["text"], ensure_ascii=False)
        content.append({"type": "text", "text": text + "\n"})
        if entry.get("image"):
            image = Image.open(io.BytesIO(base64.b64decode(entry["image"], validate=True))).convert(
                "RGB"
            )
            content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": request["prompt"]})
    messages = [
        {"role": "system", "content": request["system"]},
        {"role": "user", "content": content},
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)
    if inputs.input_ids.shape[1] > 6144:
        raise ValueError("Context limit")
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=request["limit"], do_sample=False, use_cache=True
        )
    reply = processor.decode(generated[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    return reply.strip()


if __name__ == "__main__":
    if sys.argv[1:] in (["install"], ["check"]):
        verify(sys.argv[1] == "install")
        print("Local Qwen3-VL assets verified")
    elif sys.argv[1:] == ["serve"]:
        worker = None
        for raw in sys.stdin.buffer:
            if worker is None:
                worker = load()
            result = generate(*worker, json.loads(raw))
            print(json.dumps({"output": result}), flush=True)
    else:
        raise SystemExit("Expected install, check or serve")
