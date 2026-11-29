from __future__ import annotations

import asyncio
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from packages.core.domain import TimeSpanMs

TRANSNET_WIDTH = 48
TRANSNET_HEIGHT = 27
TRANSNET_HF_REPOS = (
    ("Sn4kehead/TransNetV2", "transnetv2-pytorch-weights.pth"),
    ("magnusdtd/TransNetV2", "transnetv2-pytorch-weights.pth"),
    ("MiaoshouAI/transnetv2-pytorch-weights", "transnetv2-pytorch-weights.pth"),
)


@dataclass(frozen=True, slots=True)
class ShotBoundary:
    start_ms: int
    end_ms: int
    confidence: float
    transition_type: str = "cut"


def _build_transnet_module() -> Any:
    import torch
    from torch import nn
    from torch.nn import functional

    class Conv3DConfigurable(nn.Module):
        def __init__(
            self,
            in_filters: int,
            filters: int,
            dilation_rate: int,
            separable: bool = True,
            use_bias: bool = True,
        ) -> None:
            super().__init__()
            if separable:
                conv1 = nn.Conv3d(
                    in_filters,
                    2 * filters,
                    kernel_size=(1, 3, 3),
                    dilation=(1, 1, 1),
                    padding=(0, 1, 1),
                    bias=False,
                )
                conv2 = nn.Conv3d(
                    2 * filters,
                    filters,
                    kernel_size=(3, 1, 1),
                    dilation=(dilation_rate, 1, 1),
                    padding=(dilation_rate, 0, 0),
                    bias=use_bias,
                )
                self.layers = nn.ModuleList([conv1, conv2])
            else:
                conv = nn.Conv3d(
                    in_filters,
                    filters,
                    kernel_size=3,
                    dilation=(dilation_rate, 1, 1),
                    padding=(dilation_rate, 1, 1),
                    bias=use_bias,
                )
                self.layers = nn.ModuleList([conv])

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            x = inputs
            for layer in self.layers:
                x = layer(x)
            return x

    class DilatedDCNNV2(nn.Module):
        def __init__(
            self,
            in_filters: int,
            filters: int,
            batch_norm: bool = True,
            activation: Any = None,
        ) -> None:
            super().__init__()
            self.Conv3D_1 = Conv3DConfigurable(in_filters, filters, 1, use_bias=not batch_norm)
            self.Conv3D_2 = Conv3DConfigurable(in_filters, filters, 2, use_bias=not batch_norm)
            self.Conv3D_4 = Conv3DConfigurable(in_filters, filters, 4, use_bias=not batch_norm)
            self.Conv3D_8 = Conv3DConfigurable(in_filters, filters, 8, use_bias=not batch_norm)
            self.bn = nn.BatchNorm3d(filters * 4, eps=1e-3) if batch_norm else None
            self.activation = activation

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            x = torch.cat(
                [
                    self.Conv3D_1(inputs),
                    self.Conv3D_2(inputs),
                    self.Conv3D_4(inputs),
                    self.Conv3D_8(inputs),
                ],
                dim=1,
            )
            if self.bn is not None:
                x = self.bn(x)
            if self.activation is not None:
                x = self.activation(x)
            return x

    class StackedDDCNNV2(nn.Module):
        def __init__(
            self,
            in_filters: int,
            n_blocks: int,
            filters: int,
            shortcut: bool = True,
        ) -> None:
            super().__init__()
            self.shortcut = shortcut
            self.DDCNN = nn.ModuleList(
                [
                    DilatedDCNNV2(
                        in_filters if i == 1 else filters * 4,
                        filters,
                        activation=functional.relu if i != n_blocks else None,
                    )
                    for i in range(1, n_blocks + 1)
                ]
            )
            self.pool = nn.AvgPool3d(kernel_size=(1, 2, 2))

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            x = inputs
            shortcut: torch.Tensor | None = None
            for block in self.DDCNN:
                x = block(x)
                if shortcut is None:
                    shortcut = x
            x = functional.relu(x)
            if self.shortcut and shortcut is not None:
                x = x + shortcut
            return self.pool(x)

    class FrameSimilarity(nn.Module):
        def __init__(
            self,
            in_filters: int,
            similarity_dim: int = 128,
            lookup_window: int = 101,
            output_dim: int = 128,
            use_bias: bool = True,
        ) -> None:
            super().__init__()
            self.projection = nn.Linear(in_filters, similarity_dim, bias=use_bias)
            self.fc = nn.Linear(lookup_window, output_dim)
            self.lookup_window = lookup_window

        def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
            x = torch.cat([torch.mean(feat, dim=[3, 4]) for feat in inputs], dim=1)
            x = torch.transpose(x, 1, 2)
            x = functional.normalize(self.projection(x), p=2, dim=2)
            batch_size, time_window = x.shape[0], x.shape[1]
            sims = torch.bmm(x, x.transpose(1, 2))
            pad = (self.lookup_window - 1) // 2
            sims_padded = functional.pad(sims, [pad, pad])
            b_idx = torch.arange(0, batch_size, device=x.device).view(batch_size, 1, 1).repeat(
                1, time_window, self.lookup_window
            )
            t_idx = torch.arange(0, time_window, device=x.device).view(1, time_window, 1).repeat(
                batch_size, 1, self.lookup_window
            )
            l_idx = (
                torch.arange(0, self.lookup_window, device=x.device)
                .view(1, 1, self.lookup_window)
                .repeat(batch_size, time_window, 1)
                + t_idx
            )
            return functional.relu(self.fc(sims_padded[b_idx, t_idx, l_idx]))

    class ColorHistograms(nn.Module):
        def __init__(self, lookup_window: int = 101, output_dim: int = 128) -> None:
            super().__init__()
            self.fc = nn.Linear(lookup_window, output_dim)
            self.lookup_window = lookup_window

        @staticmethod
        def compute_color_histograms(frames: torch.Tensor) -> torch.Tensor:
            frames_i = frames.int()
            batch_size, time_window, height, width, _ = frames_i.shape
            flat = frames_i.view(batch_size * time_window, height * width, 3)
            r, g, b = flat[:, :, 0] >> 5, flat[:, :, 1] >> 5, flat[:, :, 2] >> 5
            binned = (r << 6) + (g << 3) + b
            prefix = (torch.arange(0, batch_size * time_window, device=frames.device) << 9).view(
                -1, 1
            )
            binned = (binned + prefix).view(-1)
            hist = torch.zeros(
                batch_size * time_window * 512, dtype=torch.int32, device=frames.device
            )
            hist.scatter_add_(
                0, binned, torch.ones(len(binned), dtype=torch.int32, device=frames.device)
            )
            return functional.normalize(hist.view(batch_size, time_window, 512).float(), p=2, dim=2)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            x = self.compute_color_histograms(inputs)
            batch_size, time_window = x.shape[0], x.shape[1]
            sims = torch.bmm(x, x.transpose(1, 2))
            pad = (self.lookup_window - 1) // 2
            sims_padded = functional.pad(sims, [pad, pad])
            b_idx = torch.arange(0, batch_size, device=x.device).view(batch_size, 1, 1).repeat(
                1, time_window, self.lookup_window
            )
            t_idx = torch.arange(0, time_window, device=x.device).view(1, time_window, 1).repeat(
                batch_size, 1, self.lookup_window
            )
            l_idx = (
                torch.arange(0, self.lookup_window, device=x.device)
                .view(1, 1, self.lookup_window)
                .repeat(batch_size, time_window, 1)
                + t_idx
            )
            return functional.relu(self.fc(sims_padded[b_idx, t_idx, l_idx]))

    class TransNetV2Net(nn.Module):
        def __init__(self, F: int = 16, L: int = 3, S: int = 2, D: int = 1024) -> None:
            super().__init__()
            self.SDDCNN = nn.ModuleList(
                [StackedDDCNNV2(in_filters=3, n_blocks=S, filters=F)]
                + [
                    StackedDDCNNV2(in_filters=(F * 2 ** (i - 1)) * 4, n_blocks=S, filters=F * 2**i)
                    for i in range(1, L)
                ]
            )
            self.frame_sim_layer = FrameSimilarity(
                sum((F * 2**i) * 4 for i in range(L)),
                lookup_window=101,
                output_dim=128,
                similarity_dim=128,
                use_bias=True,
            )
            self.color_hist_layer = ColorHistograms(lookup_window=101, output_dim=128)
            self.dropout = nn.Dropout(0.5)
            output_dim = ((F * 2 ** (L - 1)) * 4) * 3 * 6 + 128 + 128
            self.fc1 = nn.Linear(output_dim, D)
            self.cls_layer1 = nn.Linear(D, 1)
            self.cls_layer2 = nn.Linear(D, 1)
            self.eval()

        def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            x = inputs.permute([0, 4, 1, 2, 3]).float().div_(255.0)
            block_features: list[torch.Tensor] = []
            for block in self.SDDCNN:
                x = block(x)
                block_features.append(x)
            x = x.permute(0, 2, 3, 4, 1)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = torch.cat([self.frame_sim_layer(block_features), x], 2)
            x = torch.cat([self.color_hist_layer(inputs), x], 2)
            x = functional.relu(self.fc1(x))
            x = self.dropout(x)
            return self.cls_layer1(x), {"many_hot": self.cls_layer2(x)}

    return TransNetV2Net()


def predictions_to_shot_runs(
    predictions: np.ndarray, *, threshold: float = 0.5
) -> list[tuple[int, int, float]]:
    """Extract contiguous (start_idx, end_idx_inclusive, max_prob) shot transition runs."""
    preds = np.asarray(predictions, dtype=np.float32).reshape(-1)
    if preds.size == 0:
        return []
    above = (preds >= threshold).astype(np.uint8)
    runs: list[tuple[int, int, float]] = []
    idx = 0
    n = above.size
    while idx < n:
        if above[idx] == 1:
            start = idx
            while idx + 1 < n and above[idx + 1] == 1:
                idx += 1
            end = idx
            runs.append((start, end, float(preds[start : end + 1].max())))
        idx += 1
    return runs


def predictions_to_cut_timestamps_ms(
    predictions: np.ndarray,
    *,
    fps: float = 30.0,
    offset_ms: int = 0,
    threshold: float = 0.5,
) -> list[int]:
    """Convert frame-level cut probabilities into sorted shot cut timestamps in ms."""
    runs = predictions_to_shot_runs(predictions, threshold=threshold)
    cuts: list[int] = []
    total = len(predictions)
    for start, end, _conf in runs:
        # Transition ends at `end`; next shot starts at `end + 1` (or `start` if at edge)
        cut_frame = min(total - 1, end + 1) if end + 1 < total else start
        if cut_frame <= 0:
            continue
        ts_ms = offset_ms + round(cut_frame * 1000.0 / max(1e-3, fps))
        if not cuts or ts_ms > cuts[-1]:
            cuts.append(ts_ms)
    return cuts


def predictions_to_shots(
    predictions: np.ndarray,
    *,
    fps: float = 30.0,
    offset_ms: int = 0,
    duration_ms: int | None = None,
    threshold: float = 0.5,
) -> list[ShotBoundary]:
    """Convert frame-level cut probabilities into contiguous ShotBoundary spans."""
    n = len(predictions)
    if n == 0:
        return []
    total_ms = (
        offset_ms + duration_ms
        if duration_ms is not None
        else offset_ms + max(1, round(n * 1000.0 / max(1e-3, fps)))
    )
    if total_ms <= offset_ms:
        return []

    runs = predictions_to_shot_runs(predictions, threshold=threshold)
    cut_points: list[tuple[int, float, str]] = []
    for start, end, conf in runs:
        cut_frame = end + 1
        if cut_frame <= 0 or cut_frame >= n:
            continue
        ts_ms = offset_ms + round(cut_frame * 1000.0 / max(1e-3, fps))
        if ts_ms <= offset_ms or ts_ms >= total_ms:
            continue
        t_type = "cut" if (end - start + 1) <= 2 else "gradual"
        cut_points.append((ts_ms, conf, t_type))

    shots: list[ShotBoundary] = []
    prev_ms = offset_ms
    prev_conf = 1.0
    prev_type = "cut"
    for ts_ms, conf, t_type in cut_points:
        if ts_ms > prev_ms:
            shots.append(
                ShotBoundary(
                    start_ms=prev_ms,
                    end_ms=ts_ms,
                    confidence=prev_conf,
                    transition_type=prev_type,
                )
            )
            prev_ms = ts_ms
            prev_conf = conf
            prev_type = t_type

    if total_ms > prev_ms:
        shots.append(
            ShotBoundary(
                start_ms=prev_ms,
                end_ms=total_ms,
                confidence=prev_conf,
                transition_type=prev_type,
            )
        )
    return shots


class TransNetAdapter:
    """TransNetV2 shot boundary detector operating on 48x27 RGB frames."""

    def __init__(
        self,
        *,
        weights_path: Path | str | None = None,
        device: str | None = None,
        threshold: float = 0.5,
        model: Any = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.device = device
        self.threshold = threshold
        self._model = model
        self._resolved_device: str | None = device

    def _resolve_weights_file(self) -> Path:
        if self.weights_path is not None:
            if not self.weights_path.is_file():
                raise FileNotFoundError(f"TransNetV2 weights not found: {self.weights_path}")
            return self.weights_path

        from huggingface_hub import hf_hub_download

        last_err: Exception | None = None
        for repo_id, filename in TRANSNET_HF_REPOS:
            try:
                downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
                return Path(downloaded)
            except (OSError, RuntimeError, ValueError) as exc:
                last_err = exc
        raise RuntimeError(
            "Unable to download TransNetV2 PyTorch weights from HuggingFace"
        ) from last_err

    def load(self) -> None:
        """Build TransNetV2 model and load pre-trained weights onto target device."""
        if self._model is not None:
            return

        import torch

        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = _build_transnet_module()
        weights_file = self._resolve_weights_file()
        state_dict = torch.load(str(weights_file), map_location="cpu", weights_only=True)
        net.load_state_dict(state_dict)
        net.to(target_device)
        net.eval()
        self._model = net
        self._resolved_device = target_device

    def unload(self) -> None:
        """Release model references and clear CUDA cache."""
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def predict_raw(self, frames_48x27: np.ndarray) -> np.ndarray:
        """Run sliding-window TransNetV2 inference on (T, 27, 48, 3) uint8 RGB frames."""
        frames = np.asarray(frames_48x27)
        if frames.size == 0:
            return np.empty((0,), dtype=np.float32)
        if frames.ndim != 4 or frames.shape[1:] != (TRANSNET_HEIGHT, TRANSNET_WIDTH, 3):
            raise ValueError(
                f"Expected frames shape (T, {TRANSNET_HEIGHT}, {TRANSNET_WIDTH}, 3), got {frames.shape}"
            )
        if frames.dtype != np.uint8:
            frames = np.clip(frames, 0, 255).astype(np.uint8)

        self.load()
        assert self._model is not None

        import torch

        t_len = frames.shape[0]
        rem = t_len % 50
        pad_end = 25 + (50 - rem if rem != 0 else 50)
        start_pad = np.repeat(frames[:1], 25, axis=0)
        end_pad = np.repeat(frames[-1:], pad_end, axis=0)
        padded = np.concatenate([start_pad, frames, end_pad], axis=0)

        target_device = self._resolved_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        preds: list[np.ndarray] = []
        with torch.inference_mode():
            for ptr in range(0, len(padded) - 100 + 1, 50):
                batch = torch.from_numpy(padded[ptr : ptr + 100][None, ...]).to(target_device)
                out = self._model(batch)
                single = out[0] if isinstance(out, tuple) else out
                probs = torch.sigmoid(single[0, 25:75, 0]).float().cpu().numpy()
                preds.append(probs)

        if not preds:
            return np.empty((0,), dtype=np.float32)
        return np.concatenate(preds, axis=0)[:t_len].astype(np.float32)

    def detect_cuts_ms(
        self,
        frames_48x27: np.ndarray,
        *,
        fps: float = 30.0,
        offset_ms: int = 0,
        threshold: float | None = None,
    ) -> list[int]:
        """Run TransNetV2 on (T, 27, 48, 3) RGB frames and return shot cut timestamps in ms."""
        probs = self.predict_raw(frames_48x27)
        return predictions_to_cut_timestamps_ms(
            probs,
            fps=fps,
            offset_ms=offset_ms,
            threshold=self.threshold if threshold is None else threshold,
        )

    def detect_shots_from_frames(
        self,
        frames_48x27: np.ndarray,
        *,
        fps: float = 30.0,
        offset_ms: int = 0,
        duration_ms: int | None = None,
        threshold: float | None = None,
    ) -> list[ShotBoundary]:
        """Run TransNetV2 on (T, 27, 48, 3) RGB frames and return shot spans."""
        probs = self.predict_raw(frames_48x27)
        return predictions_to_shots(
            probs,
            fps=fps,
            offset_ms=offset_ms,
            duration_ms=duration_ms,
            threshold=self.threshold if threshold is None else threshold,
        )

    async def detect_shots(self, video_path: str) -> list[TimeSpanMs]:
        """ShotDetector protocol method decoding a video file to 48x27 RGB frames via PyAV."""

        def _run() -> list[TimeSpanMs]:
            import av

            frames_list: list[np.ndarray] = []
            fps = 30.0
            with av.open(video_path) as container:
                stream = container.streams.video[0]
                if stream.average_rate:
                    fps = float(stream.average_rate)
                for frame in container.decode(stream):
                    frames_list.append(
                        frame.to_ndarray(
                            width=TRANSNET_WIDTH,
                            height=TRANSNET_HEIGHT,
                            format="rgb24",
                        )
                    )
            if not frames_list:
                return []
            arr = np.stack(frames_list, axis=0)
            boundaries = self.detect_shots_from_frames(arr, fps=fps)
            return [TimeSpanMs(start_ms=b.start_ms, end_ms=b.end_ms) for b in boundaries]

        return await asyncio.to_thread(_run)


__all__ = [
    "TRANSNET_HEIGHT",
    "TRANSNET_WIDTH",
    "ShotBoundary",
    "TransNetAdapter",
    "predictions_to_cut_timestamps_ms",
    "predictions_to_shot_runs",
    "predictions_to_shots",
]
