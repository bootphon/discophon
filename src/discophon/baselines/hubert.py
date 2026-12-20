"""HuBERT finetuning."""

import json
import logging
import math
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Literal

import joblib
import polars as pl
import torch
import wandb
from minimal_hubert import HuBERT, HuBERTPretrain
from minimal_hubert.data import build_dataloader_with_labels
from minimal_hubert.features import compute_and_save_hubert_features
from minimal_hubert.kmeans import build_kmeans
from sklearn.cluster import MiniBatchKMeans
from spidr.checkpoint import Checkpointer
from spidr.config import MaskingConfig
from spidr.environment import set_seed, setup_environment, setup_pytorch
from spidr.tools import AverageMeters, profiler_context
from torch import GradScaler, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from discophon.baselines.utils import (
    LOG_INTERVAL,
    SAVE_INTERVAL,
    SEED,
    DiscophonAudioDataset,
    build_inference_dataloader,
    ft_optimizer_config,
    get_target_layers,
    hubert_ft_data_config,
    link_best_checkpoint,
    patch_manifest_with_paths,
    patch_manifest_with_units,
    read_completed_fileids,
    read_validation_losses,
    tristage_scheduler,
)
from discophon.data import units_filename

logger = logging.getLogger(__name__)


def fit_kmeans_from_checkpoint(
    manifest: str,
    checkpoint: str | Path,
    root_features: str | Path,
    layer: int,
    n_clusters: int,
    seed: int,
) -> MiniBatchKMeans:
    compute_and_save_hubert_features(manifest, root_features, checkpoint, layer)
    kmeans = build_kmeans(n_clusters, seed=seed)
    features = torch.concat([torch.load(p, mmap=True) for p in sorted(Path(root_features).rglob("*.pt"))])
    kmeans.fit(features)
    inertia = -kmeans.score(features) / len(features)
    logger.info("K-means inertia: %s", inertia)
    return kmeans


def finetune_hubert(
    name: str,
    project: str,
    workdir: str | Path,
    checkpoint: str | Path,
    manifest: str,
    *,
    n_clusters: int,
    target_layer: int,
) -> None:
    """Finetune HuBERT on DiscoPhon data with the default configuration.

    The targets are the units of a K-means with `n_clusters` clusters, fitted on the features of the pretrained
    model at `target_layer` on the finetuning data. It is saved to
    `{workdir}/{project}/{name}/km{n_clusters}-targets-l{target_layer}.joblib`.

    Args:
        name: Name of the run
        project: Wandb project
        workdir: Path to workdir
        checkpoint: Path to pretrained checkpoint, or HuggingFace model identifier
        manifest: Path to the manifest
        n_clusters: Number of clusters
        target_layer: Target layer

    """
    cfg = ft_optimizer_config()
    with ExitStack() as stack:
        # Common setup
        set_seed(SEED)
        setup_pytorch(use_deterministic=False)
        setup_environment()
        rundir = Path(workdir) / project / name
        rundir.mkdir(parents=True, exist_ok=True)
        wandb.init(project=project, name=name, mode="offline", dir=workdir)
        stack.callback(wandb.finish)
        device = torch.device("cuda")

        # HuBERT data setup. When resuming, keep the targets the checkpoints were trained on.
        new_manifest = rundir / "manifest-with-units.jsonl"
        if not new_manifest.is_file():
            temp_manifest = stack.enter_context(NamedTemporaryFile(suffix=".csv"))
            temp_features = stack.enter_context(TemporaryDirectory(prefix="features-", dir=rundir))
            patch_manifest_with_paths(manifest, temp_manifest.name)
            kmeans = fit_kmeans_from_checkpoint(
                temp_manifest.name,
                checkpoint,
                temp_features,
                target_layer,
                n_clusters,
                SEED,
            )
            joblib.dump(kmeans, rundir / f"km{n_clusters}-targets-l{target_layer}.joblib")
            partial_manifest = new_manifest.with_suffix(".part")
            patch_manifest_with_units(temp_manifest.name, partial_manifest, temp_features, kmeans)
            partial_manifest.replace(new_manifest)
        loader = build_dataloader_with_labels(hubert_ft_data_config(str(new_manifest)), MaskingConfig())

        # HuBERT, with new label embeddings for the new targets (initialized like in minimal_hubert)
        model = HuBERTPretrain.from_pretrained(checkpoint)
        final_dim = model.logit_generator.label_embeddings.size(1)
        model.logit_generator.label_embeddings = nn.Parameter(nn.init.uniform_(torch.empty(n_clusters, final_dim)))
        model.num_classes = n_clusters
        model = model.to(device).train()

        # Common setup
        optimizer = AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=cfg.betas,
            eps=cfg.eps,
            fused=True,
        )
        scaler = GradScaler("cuda")
        scheduler = tristage_scheduler(
            optimizer,
            warmup_steps=cfg.warmup_steps,
            hold_steps=cfg.hold_steps,
            decay_steps=cfg.decay_steps,
        )
        ckpt = Checkpointer(rundir, SAVE_INTERVAL)
        ckpt.init_state(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)
        ckpt.load_existing_run()
        step, epoch = int(ckpt.step), int(ckpt.epoch)
        stack.callback(lambda: ckpt.save(step, epoch))
        meters = AverageMeters(["loss", "grad_norm", "batch_size", "feature_loss"], device=device)
        profiler = stack.enter_context(profiler_context(rundir / "trace.html"))
        pbar = stack.enter_context(tqdm(total=cfg.max_steps, initial=step))
        if torch.cuda.get_device_capability() >= (8, 0):
            model.compile(dynamic=True)
            dtype = torch.bfloat16
        else:
            dtype = torch.float16

        # Training loop
        while step < cfg.max_steps:
            epoch += 1
            loader.batch_sampler.set_epoch(epoch)  # ty: ignore[missing-attribute]
            for waveforms, labels, attn_mask, mask in loader:
                if step >= cfg.max_steps:
                    break
                with torch.autocast("cuda", dtype):
                    loss, outputs = model(
                        waveforms.to(device),
                        labels.to(device),
                        mask=mask.to(device),
                        attention_mask=attn_mask.to(device) if attn_mask is not None else None,
                    )
                loss = loss.mean()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = clip_grad_norm_(model.parameters(), cfg.max_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                lr = scheduler.get_last_lr()[0]
                scheduler.step()
                step += 1
                meters.update(
                    loss=loss.detach(),
                    batch_size=waveforms.size(0),
                    grad_norm=grad_norm,
                    feature_loss=outputs["feature_loss"],
                )
                pbar.update()
                if step % LOG_INTERVAL == 0:
                    infos = meters.pop() | {"lr": lr, "step": step, "epoch": epoch}
                    wandb.log(infos)
                    pbar.set_postfix(loss=infos["loss"], feature_loss=infos["feature_loss"])
                ckpt.save(step, epoch)
                profiler.step()
        ckpt.save_final(step, epoch)


@torch.no_grad()
def validate_hubert(
    model: HuBERTPretrain, loader: DataLoader, device: torch.device, dtype: torch.dtype
) -> dict[str, float | None]:
    model.eval()
    total_loss = torch.zeros(1, device=device)
    total_feature_loss = torch.zeros(1, device=device)
    for waveforms, labels, attn_mask, mask in loader:
        with torch.autocast("cuda", dtype):
            loss, outputs = model(
                waveforms.to(device),
                labels.to(device),
                mask=mask.to(device),
                attention_mask=attn_mask.to(device) if attn_mask is not None else None,
            )
        total_loss += loss.mean()
        total_feature_loss += outputs["feature_loss"]
    total_loss /= len(loader)
    total_feature_loss /= len(loader)
    losses = {"loss": total_loss.item(), "feature_loss": total_feature_loss.item()}
    return {k: v if math.isfinite(v) else None for k, v in losses.items()}


def validate_all_hubert_checkpoints(
    output: str | Path,
    checkpoints: str | Path,
    manifest: str | Path,
    pretrained: str | Path,
    target_layer: int,
    *,
    seed: int = 0,
) -> None:
    """Compute the validation loss of every checkpoint of a HuBERT finetuning, and link the best one to `best.pt`.

    The targets are the K-means units saved by [`finetune_hubert`][discophon.baselines.finetune_hubert] in
    `checkpoints/km{K}-targets-l{target_layer}.joblib`, computed on the features of the `pretrained` model at
    `target_layer`.
    Every checkpoint is evaluated with the same masks and crops. The checkpoints already validated on the same
    manifest in `output` are skipped, and their losses are reused to choose the best one.

    Args:
        output: JSONL file to which the losses of each checkpoint are appended
        checkpoints: Directory with the `step_*.pt` checkpoints and the K-means, where `best.pt` is created
        manifest: Manifest of the validation files
        pretrained: Path to the pretrained checkpoint the finetuning started from
        target_layer: Layer of the pretrained model used to fit the K-means
        seed: Random seed of the masks and crops

    Raises:
        ValueError: If there is no checkpoint in `checkpoints`, or not exactly one K-means of the targets.

    """
    set_seed(seed)
    setup_pytorch(use_deterministic=False)
    setup_environment()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
    paths = sorted(Path(checkpoints).glob("step_*.pt"))
    if not paths:
        raise ValueError(f"No step checkpoints found in {checkpoints}")
    group = Path(manifest).stem.removeprefix("manifest-")
    done = read_validation_losses(output, group)
    steps = {path: int(path.stem.removeprefix("step_")) for path in paths}
    results = [done[step] for step in steps.values() if step in done]
    if pending := [path for path, step in steps.items() if step not in done]:
        kmeans_paths = list(Path(checkpoints).glob(f"km*-targets-l{target_layer}.joblib"))
        if len(kmeans_paths) != 1:
            raise ValueError(
                f"Expected one K-means `km*-targets-l{target_layer}.joblib` in {checkpoints}, "
                f"found {len(kmeans_paths)}."
            )
        kmeans = joblib.load(kmeans_paths[0])
        with (
            NamedTemporaryFile(suffix=".csv") as temp_manifest,
            NamedTemporaryFile(suffix=".jsonl") as new_manifest,
            TemporaryDirectory(prefix="features-", dir=checkpoints) as temp_features,
        ):
            patch_manifest_with_paths(manifest, temp_manifest.name)
            compute_and_save_hubert_features(temp_manifest.name, temp_features, pretrained, target_layer)
            patch_manifest_with_units(temp_manifest.name, new_manifest.name, temp_features, kmeans)
            cfg = replace(hubert_ft_data_config(new_manifest.name), persistent_workers=False)
            loader = build_dataloader_with_labels(cfg, MaskingConfig())
        for path in tqdm(pending):
            model = HuBERTPretrain.from_pretrained(path).to(device)
            # Same masks and crops for every checkpoint
            loader.generator.manual_seed(seed)  # ty: ignore[missing-union-attribute]
            losses = validate_hubert(model, loader, device, dtype)
            results.append({"step": steps[path], "group": group} | losses)
            with Path(output).open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": steps[path], "group": group} | losses, separators=(",", ":")) + "\n")

    best_step = (
        pl.DataFrame(results).sort("step").filter(pl.col("loss") == pl.col("loss").min()).tail(1).to_dicts()[0]["step"]
    )
    link_best_checkpoint(Path(checkpoints), f"step_{best_step}.pt")


@torch.inference_mode()
def extract_hubert_discrete_units(
    path_dataset: str | Path,
    path_units: str | Path,
    language: str,
    split: Literal["dev", "test", "train-10min", "train-1h", "train-10h"],
    pretrained_model_name_or_path: str | Path,
    kmeans_by_layer: dict[int, MiniBatchKMeans],
    *,
    layers: int | Iterable[int] | None = None,
) -> None:
    """Extract HuBERT discrete units for all utterances of a DiscoPhon split.

    For each requested layer, the units are written to a JSONL file at
    `path_units / {layer} / units-{iso_639_3}-{split}.jsonl`, with one entry per
    utterance with keys `file` ([`str`][]) and `units` (`list[int]`).

    Args:
        path_dataset: Path to the DiscoPhon dataset.
        path_units: Output directory under which the per-layer JSONL files are written.
        language: Language identifier resolved by [`get_language`][discophon.languages.get_language],
            either name or ISO 639-3 code.
        split: Dataset split to process.
        pretrained_model_name_or_path: HuBERT checkpoint or HuggingFace model identifier.
        kmeans_by_layer: Mapping from 1-based layer index to the K-means model used to
            quantize that layer.
        layers: Layers to extract. If `None`, all the layers of `kmeans_by_layer` are used.

    Raises:
        ValueError: If a layer is not in the model, or has no K-means in `kmeans_by_layer`.

    """
    path_units = Path(path_units)
    dataset = DiscophonAudioDataset(path_dataset, language, split, normalize=True)
    model = HuBERT.from_pretrained(pretrained_model_name_or_path).eval().cuda()
    available = [i + 1 for i in range(len(model.encoder.layers))]
    layers = get_target_layers(kmeans_by_layer.keys() if layers is None else layers, available)
    if missing := layers - kmeans_by_layer.keys():
        raise ValueError(f"No K-means for the layers {sorted(missing)}.")
    outputs = {layer: path_units / f"{layer}" / units_filename(dataset.language, dataset.split) for layer in layers}
    completed = {layer: read_completed_fileids(path) for layer, path in outputs.items()}
    pending = [any(fileid not in completed[layer] for layer in outputs) for fileid in dataset.manifest["fileid"]]
    dataset.manifest = dataset.manifest.filter(pl.Series(pending, dtype=pl.Boolean))
    if dataset.manifest.is_empty():
        return
    # One file per batch: HuBERT is not batch invariant, as padding changes the statistics of its GroupNorm
    loader = build_inference_dataloader(dataset, 1)
    for [fileid], waveforms, _, _ in tqdm(loader, desc=f"{dataset.language.iso_639_3}-{dataset.split}"):
        all_features = model.get_intermediate_outputs(waveforms.cuda())
        for layer, features in enumerate(all_features, start=1):
            if layer not in outputs or fileid in completed[layer]:
                continue
            kmeans = kmeans_by_layer[layer]
            units = kmeans.predict(features.squeeze(0).cpu().numpy().astype(kmeans.cluster_centers_.dtype)).tolist()
            entry = {"file": fileid, "units": units}
            jsonl = outputs[layer]
            jsonl.parent.mkdir(exist_ok=True, parents=True)
            with jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, separators=(",", ":")) + "\n")
            completed[layer].add(fileid)


@torch.inference_mode()
def extract_hubert_continuous_features(
    path_dataset: str | Path,
    path_features: str | Path,
    language: str,
    split: Literal["dev", "test", "train-10min", "train-1h", "train-10h"],
    pretrained_model_name_or_path: str | Path,
    *,
    layers: int | Iterable[int] | None = None,
) -> None:
    """Extract HuBERT continuous features for all utterances of a DiscoPhon split.

    For each requested layer, the features are saved as PyTorch tensors at
    `path_features / {layer} / {iso_639_3} / {split} / {fileid}.pt`.

    Args:
        path_dataset: Path to the DiscoPhon dataset.
        path_features: Output directory under which per-layer feature tensors are written.
        language: Language identifier resolved by [`get_language`][discophon.languages.get_language],
            either name or ISO 639-3 code.
        split: Dataset split to process.
        pretrained_model_name_or_path: HuBERT checkpoint or HuggingFace model identifier.
        layers: Layers to extract. If `None`, all encoder layers are used.

    Files whose features already exist for all requested layers are skipped, so the extraction can be resumed.

    """
    path_features = Path(path_features)
    dataset = DiscophonAudioDataset(path_dataset, language, split, normalize=True)
    model = HuBERT.from_pretrained(pretrained_model_name_or_path).eval().cuda()
    layers = get_target_layers(layers, [i + 1 for i in range(len(model.encoder.layers))])
    directories = {layer: path_features / f"{layer}" / dataset.language.iso_639_3 / dataset.split for layer in layers}
    pending = [
        any(not (directory / f"{fileid}.pt").is_file() for directory in directories.values())
        for fileid in dataset.manifest["fileid"]
    ]
    dataset.manifest = dataset.manifest.filter(pl.Series(pending, dtype=pl.Boolean))
    if dataset.manifest.is_empty():
        return
    # One file per batch: HuBERT is not batch invariant, as padding changes the statistics of its GroupNorm
    loader = build_inference_dataloader(dataset, 1)
    for [fileid], waveforms, _, _ in tqdm(loader, desc=f"{dataset.language.iso_639_3}-{dataset.split}"):
        all_features = model.get_intermediate_outputs(waveforms.cuda())
        for layer, features in enumerate(all_features):
            if layer + 1 not in layers:
                continue
            path = directories[layer + 1] / f"{fileid}.pt"
            path.parent.mkdir(exist_ok=True, parents=True)
            partial = path.with_suffix(".pt.part")  # Written atomically to resume safely if interrupted
            torch.save(features.squeeze(0).cpu(), partial)
            partial.replace(path)
