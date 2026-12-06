import json
import math
from collections.abc import Iterable
from pathlib import Path

import polars as pl
import torch
from sklearn.cluster import MiniBatchKMeans
from spidr.config import DEFAULT_CONV_LAYER_CONFIG, SAMPLE_RATE, DataConfig, OptimizerConfig
from spidr.data import read_manifest
from spidr.data.dataset import BucketizeBatchSampler, conv_length
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.optim import Optimizer, lr_scheduler
from torch.utils.data import DataLoader, Dataset
from torchcodec.decoders import WavDecoder
from tqdm import tqdm

from discophon.data import manifest_filename
from discophon.languages import get_language

SEED = 0
SAVE_INTERVAL = 1_000
LOG_INTERVAL = 200


def read_completed_fileids(path: str | Path) -> set[str]:
    """Read file IDs already present in an append-only JSONL output."""
    path = Path(path)
    if not path.is_file():
        return set()
    completed = set()
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            try:
                entry = json.loads(line)
            except ValueError as error:
                raise ValueError(f"Corrupt units file {path}, line {number}: {error}") from error
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("file"), str)
                or not isinstance(entry.get("units"), list)
                or any(type(unit) is not int or unit < 0 for unit in entry["units"])
            ):
                raise ValueError(
                    f"Corrupt units file {path}, line {number}: "
                    "expected a file string and a list of nonnegative integer units"
                )
            completed.add(entry["file"])
    return completed


def read_validation_losses(path: str | Path, group: str) -> dict[int, dict]:
    """Read the losses of the checkpoints already validated on `group`, from an append-only JSONL output."""
    path = Path(path)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as lines:
        entries = [json.loads(line) for line in lines if line.strip()]
    return {entry["step"]: entry for entry in entries if entry["group"] == group}


def link_best_checkpoint(directory: Path, target: str) -> None:
    """Create or update best.pt without overwriting a regular checkpoint file."""
    link = directory / "best.pt"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(target)


class DiscophonAudioDataset(Dataset):
    """Small dataset interface to DiscoPhon audio data."""

    def __init__(self, root: Path | str, language: str, split: str, *, normalize: bool) -> None:
        super().__init__()
        self.normalize = normalize
        self.root, self.language, self.split = Path(root), get_language(language), split
        self.manifest = read_manifest(self.root / "manifest" / manifest_filename(self.language, self.split))

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> tuple[str, torch.Tensor]:
        fileid = self.manifest[index, "fileid"]
        path = self.root / "audio" / self.language.iso_639_3 / self.split / f"{fileid}.wav"
        samples = WavDecoder(path).get_all_samples()
        waveform = samples.data
        if samples.sample_rate != SAMPLE_RATE or waveform.size(0) != 1:
            raise ValueError(
                f"Expected mono audio at {SAMPLE_RATE} Hz for {path}, "
                f"got {waveform.size(0)} channel(s) at {samples.sample_rate} Hz."
            )
        if self.normalize:
            waveform = F.layer_norm(waveform, waveform.shape)
        return fileid, waveform.squeeze()


def collate_fn(waveforms: list[Tensor]) -> tuple[Tensor, Tensor | None, Tensor]:
    wav_lengths = torch.tensor([w.size(0) for w in waveforms])
    wavs = pad_sequence(waveforms, batch_first=True)
    feat_lengths = conv_length(DEFAULT_CONV_LAYER_CONFIG, wav_lengths)
    batch_size, max_len = wavs.size(0), int(feat_lengths.max())
    padding_mask = torch.arange(max_len).expand(batch_size, max_len) >= feat_lengths[:, None]
    attn_mask = ~padding_mask[:, None, None, :] if bool(padding_mask.any()) else None
    return wavs, attn_mask, feat_lengths


def _collate_with_fileids(batch: list[tuple[str, Tensor]]) -> tuple[list[str], Tensor, Tensor | None, Tensor]:
    fileids, waveforms = zip(*batch, strict=True)
    wavs, attn_mask, feat_lengths = collate_fn(list(waveforms))
    return list(fileids), wavs, attn_mask, feat_lengths


def build_inference_dataloader(
    dataset: DiscophonAudioDataset,
    batch_size: int,
    *,
    num_buckets: int = 5,
    num_workers: int = 10,
) -> DataLoader:
    batch_sampler = BucketizeBatchSampler(
        lengths=dataset.manifest["num_samples"].to_list(),
        num_buckets=num_buckets,
        min_len=0,
        max_len=None,
        max_token_count=None,
        batch_size=batch_size,
        seed=SEED,
        bucket_method="percentile",
        shuffle=False,
        drop_last=False,
    )
    return DataLoader(dataset, batch_sampler=batch_sampler, num_workers=num_workers, collate_fn=_collate_with_fileids)


def ft_optimizer_config() -> OptimizerConfig:
    return OptimizerConfig(
        lr=5e-5,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        max_steps=20_000,
        eps=1e-6,
        max_norm=10.0,
        warmup_steps=600,
        hold_steps=9_400,
        decay_steps=10_000,
    )


def hubert_ft_data_config(manifest: str) -> DataConfig:
    return DataConfig(
        manifest,
        min_sample_size=0,
        max_sample_size=250_000,
        max_batch_length=2_800_000,
        num_buckets=5,
        num_workers=10,
        prefetch_factor=2,
        bucket_method="percentile",
    )


def spidr_ft_data_config(manifest: str) -> DataConfig:
    return DataConfig(
        manifest,
        min_sample_size=0,
        max_sample_size=320_000,
        max_batch_length=3_800_000,
        num_buckets=5,
        num_workers=10,
        prefetch_factor=2,
        bucket_method="percentile",
    )


def tristage_scheduler(
    opt: Optimizer,
    *,
    warmup_steps: int,
    hold_steps: int,
    decay_steps: int,
    init_lr_scale: float = 1e-2,
    final_lr_scale: float = 1e-2,
) -> lr_scheduler.SequentialLR:
    warmup = lr_scheduler.LinearLR(opt, start_factor=init_lr_scale, total_iters=warmup_steps)
    hold = lr_scheduler.LinearLR(opt, start_factor=1.0, total_iters=hold_steps)
    decay = lr_scheduler.LambdaLR(opt, lambda step: math.exp(math.log(final_lr_scale) * step / decay_steps))
    return lr_scheduler.SequentialLR(opt, [warmup, hold, decay], [warmup_steps, hold_steps + warmup_steps])


def patch_manifest_with_paths(src: str | Path, dest: str | Path) -> None:
    manifest = read_manifest(src)
    if "path" not in manifest.columns:
        directory = Path(src).resolve().parent
        discophon = directory.parent.parent if directory.parent.name == "supplementary" else directory.parent
        lang = Path(src).stem.split("-")[1]
        audios = discophon / "audio" / lang / "all"
        if not audios.is_dir():
            raise ValueError(f"Audio directory does not exist: {audios}")
        manifest = manifest.with_columns(path=pl.concat_str(pl.lit(str(audios) + "/"), "fileid", pl.lit(".wav")))
    manifest.write_csv(dest)


def patch_manifest_with_units(
    src: str | Path,
    dest: str | Path,
    root_features: str | Path,
    kmeans: MiniBatchKMeans,
) -> None:
    root = Path(root_features)
    manifest = read_manifest(src)
    new_manifest = []
    for row in tqdm(manifest.iter_rows(named=True), total=manifest.height):
        features = torch.load(root / f"{row['fileid']}.pt")
        units = kmeans.predict(features.numpy().astype(kmeans.cluster_centers_.dtype)).tolist()
        new_manifest.append(row | {"units": units})
    pl.DataFrame(new_manifest).write_ndjson(dest)


def get_target_layers(layers: int | Iterable[int] | None, available: Iterable[int]) -> set[int]:
    available = set(available)
    if layers is None:
        return available
    if isinstance(layers, int):
        if layers in available:
            return {layers}
        raise ValueError(f"Invalid layer: {layers}")
    layers = set(layers)
    if layers & available != layers:
        raise ValueError(f"Some of the requested layers ({layers}) are not available (choose among: {available})")
    return layers
