"""Download and prepare the DiscoPhon benchmark dataset."""

import argparse
import contextlib
import hashlib
import io
import os
import re
import shutil
import sys
import tarfile
import warnings
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import IO

import polars as pl
import requests
import soundfile as sf
import soxr
from datacollective import DatasetDetails, download_dataset, list_datasets
from tqdm import tqdm

from discophon.data import SAMPLE_RATE, manifest_filename
from discophon.languages import ISO6393_TO_CV, Language, all_languages, commonvoice_languages, get_language

__all__ = [
    "MissingClipsError",
    "check_commonvoice",
    "download_benchmark",
    "download_supplementary",
    "prepare_commonvoice",
]

BENCHMARK_URL = "https://cognitive-ml.fr/downloads/phoneme-discovery/discophon_data.tar.gz"
BENCHMARK_SHA256 = "9115ed8096e951e82d07809224320c191a00470e10a5cf3f8d3366203b96fb5b"
BENCHMARK_SIZE = 5374751768
SUPPLEMENTARY_URL = "https://cognitive-ml.fr/downloads/phoneme-discovery/discophon_supplementary.tar.gz"
SUPPLEMENTARY_AUDIO_URL = "https://cognitive-ml.fr/downloads/phoneme-discovery/discophon_supplementary_audio_{iso}.tar"
MDC_API_URL = "https://mozilladatacollective.com/api"
COMMONVOICE_RELEASE = re.compile(r"^Common Voice Scripted Speech (\d+)\.(\d+) - ")


class MissingClipsError(ValueError):
    """Raised when a Common Voice release does not contain all the clips needed by DiscoPhon."""

    def __init__(self, missing: set[str], n_needed: int, release: str) -> None:
        self.missing = sorted(missing)
        super().__init__(
            f"\n{'!' * 80}\n"
            f"{len(missing)} of the {n_needed} clips needed by DiscoPhon are missing from {release}.\n"
            "The DiscoPhon dataset cannot be rebuilt from this release. Missing clips:\n"
            + "\n".join(f"  {clip}" for clip in self.missing)
            + f"\n{'!' * 80}"
        )


def extract_archive(archive: Path, root: str, destination: Path) -> None:
    """Extract the `.tar` or `.tar.gz` `archive`, all under `root/`, into `destination` (without `root/`)."""
    with tarfile.open(archive, "r:*") as tar:
        for member in tqdm(tar, desc="Extracting", unit=" files"):
            found, _, parts = member.name.partition("/")
            if found != root:
                raise ValueError(f"Unexpected tarfile: root is {found} but should be '{root}'")
            if not parts:  # The root directory itself
                continue
            member.name = parts
            tar.extract(member, path=destination, filter="data")


def download_benchmark(path_dataset: str | Path) -> None:
    """Download and extract the DiscoPhon assets: manifests, alignments, items, and the audio we distribute.

    Arguments:
        path_dataset: Target path to the DiscoPhon dataset.

    """
    path_dataset = Path(path_dataset)
    path_dataset.mkdir(exist_ok=True, parents=True)
    done = path_dataset / ".discophon_data.sha256"  # Written once this archive is extracted
    if done.is_file() and done.read_text().strip() == BENCHMARK_SHA256:
        print(f"Benchmark assets already in {path_dataset}, skipped (remove {done.name} to download them again)")
        return
    archive = path_dataset / "discophon_data.tar.gz"
    offset = archive.stat().st_size if archive.is_file() else 0  # Resume an interrupted download
    if offset < BENCHMARK_SIZE:
        with requests.get(BENCHMARK_URL, headers={"Range": f"bytes={offset}-"}, stream=True, timeout=60) as response:
            response.raise_for_status()
            if response.status_code != 206:  # Range not supported by the server, restart from scratch
                offset = 0
            with (
                archive.open("ab" if offset else "wb") as f,
                tqdm(
                    total=BENCHMARK_SIZE,
                    initial=offset,
                    unit_scale=True,
                    unit_divisor=1024,
                    unit="B",
                    desc="Downloading",
                ) as progress,
            ):
                for chunk in response.iter_content(2**20):
                    f.write(chunk)
                    progress.update(len(chunk))
    with archive.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    if checksum != BENCHMARK_SHA256:
        archive.unlink()
        raise ValueError(f"Checksum mismatch for {archive}: expected {BENCHMARK_SHA256}, got {checksum}.")
    extract_archive(archive, "discophon_data", path_dataset)
    done.write_text(f"{BENCHMARK_SHA256}\n")
    archive.unlink()


def download_published(url: str, archive: Path) -> None:
    """Download `url` to `archive`, and check it against the SHA256 published next to it (`url.sha256`)."""
    response = requests.get(f"{url}.sha256", timeout=60)
    response.raise_for_status()
    expected = response.text.split()[0]
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0)) or None
        with (
            archive.open("wb") as f,
            tqdm(total=total, unit_scale=True, unit_divisor=1024, unit="B", desc="Downloading") as progress,
        ):
            for chunk in response.iter_content(2**20):
                f.write(chunk)
                progress.update(len(chunk))
    with archive.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    if checksum != expected:
        archive.unlink()
        raise ValueError(f"Checksum mismatch for {archive}: expected {expected}, got {checksum}.")


def missing_supplementary_audio(path_dataset: Path, language: Language) -> set[str]:
    """Return the files of the supplementary manifests of `language` that are not in the benchmark nor on disk."""
    dest = path_dataset / "audio" / language.iso_639_3 / "all"
    if wanted := supplementary_clips(path_dataset, language):
        wanted -= needed_clips(path_dataset, language)
    return {fileid for fileid in wanted if not (dest / f"{fileid}.wav").is_file()}


def download_supplementary(path_dataset: str | Path) -> None:
    """Download and extract the supplementary data of DiscoPhon to `path_dataset/supplementary`, and its audio.

    The supplementary data (larger training sets, word alignments, ...) is optional and is not part of the benchmark.
    Unlike the benchmark assets, it is not pinned: it may be updated, and downloading again replaces the previous one.
    The archives are checked against the SHA256 published next to them.

    The audio of the supplementary manifests is added to `path_dataset/audio/{iso}/all`, for the languages whose
    audio is distributed with DiscoPhon (one archive per language). It is downloaded only if some of its files are
    missing. The audio of the Common Voice languages is prepared by `prepare_commonvoice`.

    Arguments:
        path_dataset: Path to the DiscoPhon dataset, with the benchmark assets already downloaded.

    """
    path_dataset = Path(path_dataset)
    path_dataset.mkdir(exist_ok=True, parents=True)
    archive = path_dataset / "discophon_supplementary.tar.gz"
    download_published(SUPPLEMENTARY_URL, archive)
    destination = path_dataset / "supplementary"
    shutil.rmtree(destination, ignore_errors=True)  # Replace the previous version
    extract_archive(archive, "supplementary", destination)
    archive.unlink()
    commonvoice = commonvoice_languages()
    for language in (language for language in all_languages() if language not in commonvoice):
        if not missing_supplementary_audio(path_dataset, language):
            continue
        archive = path_dataset / f"discophon_supplementary_audio_{language.iso_639_3}.tar"
        download_published(SUPPLEMENTARY_AUDIO_URL.format(iso=language.iso_639_3), archive)
        extract_archive(archive, "discophon_data", path_dataset)
        archive.unlink()
        if missing := missing_supplementary_audio(path_dataset, language):
            raise ValueError(
                f"{len(missing)} files of the supplementary manifests of {language.name} are not in its "
                f"audio archive, e.g. {sorted(missing)[:3]}."
            )


def read_fileids(manifests: list[Path]) -> set[str]:
    """Return the identifiers of the files listed in `manifests` (their other columns can have different types)."""
    read = [pl.read_csv(path, columns=["fileid"], schema_overrides={"fileid": pl.String}) for path in manifests]
    return set(pl.concat(read)["fileid"].to_list()) if read else set()


def needed_clips(path_dataset: Path, language: Language) -> set[str]:
    """Return the identifiers of all the files of `language` listed in the manifests."""
    manifests = list((path_dataset / "manifest").glob(manifest_filename(language, "*")))
    if not manifests:
        raise FileNotFoundError(f"No manifest for {language.name} in {path_dataset / 'manifest'}. Download first.")
    return read_fileids(manifests)


def supplementary_clips(path_dataset: Path, language: Language) -> set[str]:
    """Return the identifiers of the files of `language` listed in the supplementary manifests, if downloaded."""
    manifests = list((path_dataset / "supplementary").glob(f"*/{manifest_filename(language, '*')}"))
    return read_fileids(manifests)


def warn_missing_supplementary(missing: set[str], language: Language, release: str) -> None:
    """Warn that some clips of the supplementary manifests are not in the Common Voice release."""
    if missing:
        warnings.warn(
            f"{len(missing)} clips of the supplementary manifests of {language.name} are missing from {release}.",
            stacklevel=2,
        )


def remaining_clips(path_dataset: Path, language: Language) -> set[str]:
    """Return the identifiers of the files of `language` listed in the manifests, but not converted to WAV yet.

    The supplementary manifests are included, if the supplementary data was downloaded.
    """
    dest = path_dataset / "audio" / language.iso_639_3 / "all"
    wanted = needed_clips(path_dataset, language) | supplementary_clips(path_dataset, language)
    return {fileid for fileid in wanted if not (dest / f"{fileid}.wav").is_file()}


def latest_release(language: Language) -> DatasetDetails:
    """Find the latest Common Voice Scripted Speech release of `language` on Mozilla Data Collective."""
    cv_code = ISO6393_TO_CV[language.iso_639_3]
    releases = {}
    for dataset in list_datasets("Common Voice Scripted Speech", locale=cv_code, results_per_page=50).items:
        if dataset.locale == cv_code and (match := COMMONVOICE_RELEASE.match(dataset.name or "")):
            releases[int(match[1]), int(match[2])] = dataset
    if not releases:
        raise ValueError(f"No Common Voice Scripted Speech release found for locale {cv_code}.")
    return releases[max(releases)]


def download_session(release: DatasetDetails) -> dict:
    """Open a download session for `release` on Mozilla Data Collective, without downloading anything."""
    if not (api_key := os.environ.get("MDC_API_KEY")):
        raise ValueError("Missing API key. Set `MDC_API_KEY` to your Mozilla Data Collective key.")
    response = requests.post(
        f"{MDC_API_URL}/datasets/{release.id}/download",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=60,
    )
    if response.status_code == 403:
        raise PermissionError(f"Access denied to {release.name} ({release.id}): {response.text}")
    response.raise_for_status()
    return response.json()


def inaccessible_releases(languages: list[str]) -> list[DatasetDetails]:
    """Return the latest Common Voice releases of `languages` whose terms have not been accepted."""
    denied = []
    for language in languages:
        release = latest_release(get_language(language))
        try:
            download_session(release)
        except PermissionError:
            denied.append(release)
    return denied


def mp3_to_wav(mp3: bytes, wav: Path) -> None:
    """Resample an MP3 clip to 16 kHz and write it to `wav`, atomically to resume safely if interrupted."""
    audio, sample_rate = sf.read(io.BytesIO(mp3))
    tmp = wav.with_suffix(".wav.part")
    sf.write(tmp, soxr.resample(audio, sample_rate, SAMPLE_RATE, "VHQ"), SAMPLE_RATE, format="WAV")
    tmp.replace(wav)


def stream_clips(archive: IO[bytes], wanted: set[str]) -> Iterator[tuple[str, bytes]]:
    """Read a Common Voice `.tar.gz` stream, and find the clips in `wanted`.

    Yields:
        The identifier and the MP3 content of each clip found.

    """
    with tarfile.open(fileobj=archive, mode="r|gz") as tar:
        for member in tqdm(tar, desc="Reading archive", unit=" files"):
            path = PurePosixPath(member.name)
            if not (member.isfile() and path.parent.name == "clips" and path.suffix == ".mp3" and path.stem in wanted):
                continue
            if (clip := tar.extractfile(member)) is not None:
                yield path.stem, clip.read()


def prepare_commonvoice(path_dataset: str | Path, language: str) -> None:
    """Download the latest Common Voice release of `language`, and convert the clips needed by DiscoPhon to WAV.

    The clips are resampled to 16 kHz directly from the archive, and written to `path_dataset/audio/${code}/all`.
    Requires the `MDC_API_KEY` environment variable, and to have accepted the release terms on Mozilla Data Collective.

    The clips of the supplementary manifests are also converted, if the supplementary data was downloaded.

    This function can be resumed if interrupted: the download restarts where it stopped, and existing WAV files
    are skipped. The archive is kept in `path_dataset/raw` until all clips are processed.

    Arguments:
        path_dataset: Path to the DiscoPhon dataset. Must already contain the manifests.
        language: Name, ISO 639-3 code, or Common Voice code of the language.

    Raises:
        MissingClipsError: If some clips listed in the manifests are not in the release. The other clips are converted.
            Clips of the supplementary manifests missing from the release only raise a warning.

    """
    path_dataset, resolved = Path(path_dataset), get_language(language)
    dest = path_dataset / "audio" / resolved.iso_639_3 / "all"
    needed = needed_clips(path_dataset, resolved)
    todo = remaining_clips(path_dataset, resolved)
    if not todo:
        return
    release = latest_release(resolved)
    archive = download_dataset(release.id, download_directory=str(path_dataset / "raw"))
    with archive.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    if release.checksum is not None and checksum != release.checksum:
        archive.unlink()
        raise ValueError(f"Checksum mismatch for {archive}: expected {release.checksum}, got {checksum}.")
    dest.mkdir(exist_ok=True, parents=True)
    with archive.open("rb") as f:
        for fileid, mp3 in stream_clips(f, todo):
            mp3_to_wav(mp3, dest / f"{fileid}.wav")
            todo.remove(fileid)
            if not todo:
                break
    archive.unlink()
    with contextlib.suppress(OSError):  # Other languages may still be downloading there
        archive.parent.rmdir()
    warn_missing_supplementary(todo - needed, resolved, release.name or release.id)
    if todo & needed:
        raise MissingClipsError(todo & needed, len(needed), release.name or release.id)


def check_commonvoice(path_dataset: str | Path, language: str) -> DatasetDetails:
    """Check that the latest Common Voice release of `language` contains all the clips needed by DiscoPhon.

    The release is streamed, and nothing is written to disk.
    Requires the `MDC_API_KEY` environment variable, and to have accepted the release terms on Mozilla Data Collective.

    Arguments:
        path_dataset: Path to the DiscoPhon dataset. Must already contain the manifests.
        language: Name, ISO 639-3 code, or Common Voice code of the language.

    Returns:
        The details of the checked release.

    Raises:
        MissingClipsError: If some clips listed in the manifests are not in the release.
            Clips of the supplementary manifests missing from the release only raise a warning.

    """
    resolved = get_language(language)
    needed = needed_clips(Path(path_dataset), resolved)
    wanted = needed | supplementary_clips(Path(path_dataset), resolved)
    release = latest_release(resolved)
    found = set()
    with requests.get(download_session(release)["downloadUrl"], stream=True, timeout=60) as response:
        response.raise_for_status()
        for fileid, _ in stream_clips(response.raw, wanted):
            found.add(fileid)
            if found == wanted:
                break
    warn_missing_supplementary(wanted - needed - found, resolved, release.name or release.id)
    if missing := needed - found:
        raise MissingClipsError(missing, len(needed), release.name or release.id)
    return release


def cli(argv: list[str] | None = None) -> None:
    """Command-line entry point for dataset download and preparation."""
    parser = argparse.ArgumentParser(
        prog="discophon.prepare",
        description="Prepare the DiscoPhon benchmark data",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="command to run")
    parser_download = subparsers.add_parser(
        "download",
        description="Download the manifests, alignments, items, and the audio distributed with DiscoPhon",
        help="download the benchmark assets",
    )
    parser_download.add_argument("data", type=Path, help="path to data directory")
    parser_download.add_argument(
        "--supplementary",
        action="store_true",
        help="also download the optional supplementary data (larger training sets, word alignments, ...), not part "
        "of the benchmark, with the audio not from Common Voice. Replaces the previously downloaded version",
    )
    parser_cv = subparsers.add_parser(
        "commonvoice",
        description="Download the latest Common Voice releases and convert the clips needed by DiscoPhon to WAV. "
        "Can be resumed if interrupted. Requires the MDC_API_KEY environment variable.",
        help="download and prepare Common Voice audio",
    )
    parser_cv.add_argument("data", type=Path, help="path to data directory")
    codes = [lang.iso_639_3 for lang in commonvoice_languages()]
    parser_cv.add_argument(
        "languages",
        nargs="*",
        choices=codes,
        metavar="LANG",
        help=f"languages, among {codes} (all if none given)",
    )
    parser_cv.add_argument(
        "--check-only",
        action="store_true",
        help="only check that the releases contain all the needed clips, by streaming them without writing to disk",
    )
    args = parser.parse_args(argv)
    match args.command:
        case "download":
            download_benchmark(args.data)
            if args.supplementary:
                download_supplementary(args.data)
        case "commonvoice":
            languages = args.languages or codes
            pending = [code for code in languages if args.check_only or remaining_clips(args.data, get_language(code))]
            if pending and not os.environ.get("MDC_API_KEY"):
                parser.error("Missing API key. Set `MDC_API_KEY` to your Mozilla Data Collective key.")
            if denied := inaccessible_releases(pending):
                sys.exit(
                    "Accept the terms of these releases on Mozilla Data Collective, then rerun:\n"
                    + "\n".join(f"  {release.name}: {release.datasetUrl}" for release in denied)
                )
            failures = []
            for code in languages:
                try:
                    if args.check_only:
                        print(f"{code}: all clips found in {check_commonvoice(args.data, code).name}")
                    else:
                        prepare_commonvoice(args.data, code)
                        print(f"{code}: all clips prepared")
                except MissingClipsError as error:
                    failures.append(f"{code}: {error}")
            if failures:
                sys.exit(
                    f"\n{'#' * 80}\nCOMMON VOICE FAILED for {len(failures)} language(s)\n{'#' * 80}\n"
                    + "\n".join(failures)
                )
        case _:
            parser.error("Invalid command")


if __name__ == "__main__":
    cli()
