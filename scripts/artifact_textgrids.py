"""Export TextGrids of a model of the artifacts dataset: gold phones and words, its units, and its predictions."""

import argparse
import json
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from discophon.data import STEP_UNITS
from discophon.languages import all_languages
from discophon.textgrid import cli as textgrid_cli

REPO = "coml/discophon-artifacts"
DURATIONS = ["0", "10min", "1h", "10h"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the benchmark dataset")
    parser.add_argument("model", help=f"Model key in {REPO}, e.g. spidr-vp20")
    parser.add_argument("duration", choices=DURATIONS, help="Finetuning duration, 0 for zero-shot")
    parser.add_argument("outdir", type=Path, help="Output directory, with one {language}/{split} folder per run")
    parser.add_argument(
        "--layer",
        type=int,
        help="Layer of the units. Default: the leaderboard layer (the one of 10h for 10min and 1h)",
    )
    args = parser.parse_args()

    info_path = hf_hub_download(REPO, f"{args.model}/info.json", repo_type="dataset")
    info = json.loads(Path(info_path).read_text(encoding="utf-8"))
    if info["step_units"] != STEP_UNITS:
        raise ValueError(f"{args.model} has units every {info['step_units']} ms, the TextGrid export needs 20 ms.")
    layer = args.layer or info["layers"]["many_to_one"].get("0" if args.duration == "0" else "10h")
    if layer is None:
        raise ValueError(f"{args.model} has no finetuned leaderboard layer, pass --layer.")

    if args.duration == "0":
        runs = {None: f"{args.model}/zero-shot/many_to_one/{layer}"}
    else:
        runs = {
            language.iso_639_3: f"{args.model}/ft-{language.iso_639_3}-{args.duration}/many_to_one/{layer}"
            for language in all_languages()
        }
    patterns = [f"{run}/units-{language or '*'}-*.jsonl" for language, run in runs.items()]
    snapshot = Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns))

    for language, run in runs.items():
        units = sorted(snapshot.glob(f"{run}/units-{language or '*'}-*.jsonl"))
        if not units:
            print(f"No units in {REPO}/{run}, skipped.")
            continue
        print(f"Exporting {run}")
        with tempfile.TemporaryDirectory() as tmp:
            for path in units:
                (Path(tmp) / path.name).symlink_to(path)
            textgrid_cli([str(args.dataset), tmp, str(args.outdir)])


if __name__ == "__main__":
    main()
