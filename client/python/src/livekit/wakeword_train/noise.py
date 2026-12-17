"""Extra background sounds (`extra_noise` in the config), added to the trainer's noise pool: public
sets that sound like games, and folders of your own recordings."""

from __future__ import annotations

import csv
import json
import logging
import random
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import data as D

logger = logging.getLogger(__name__)

FSD50K = "Fhrozen/FSD50k"
FSD50K_GAME_LABELS = frozenset(
    "Gunshot_and_gunfire Explosion Boom Fireworks "
    "Crowd Cheering Applause Chatter Yell Shout Screaming "
    "Shatter Thump_and_thud Crack Slam Whoosh_and_swoosh_and_swish Run Walk_and_footsteps "
    "Typing Computer_keyboard Tap Mechanical_fan".split()
)
# each clip has its own license: CC0 and CC BY allow commercial use, NC and Sampling+ do not
FSD50K_LICENSES = ("/publicdomain/zero/", "/licenses/by/")
MUSAN_MUSIC = "livekit/musan-music"  # CC BY, CC BY-SA and public domain tracks only
DOWNLOADS = 16  # files fetched at once
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus"}


def _read(path: str | Path) -> np.ndarray | None:
    """A file as 16 kHz mono, or None (logged) when it cannot be decoded."""
    try:
        return D._decode({"bytes": Path(path).read_bytes()})
    except Exception as e:  # noqa: BLE001
        logger.warning("skip %s: %s", path, e)
        return None


def _fsd50k_clips() -> list[str]:
    """The development clips with a game-like label and a license that allows commercial use."""
    from huggingface_hub import hf_hub_download

    def fetch(name: str) -> Path:
        return Path(hf_hub_download(FSD50K, name, repo_type="dataset"))

    details = json.loads(fetch("metadata/dev_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    with fetch("labels/dev.csv").open(encoding="utf-8", newline="") as f:
        return sorted(
            row["fname"]
            for row in csv.DictReader(f)
            if not FSD50K_GAME_LABELS.isdisjoint(row["labels"].split(","))
            and any(allowed in details[row["fname"]]["license"] for allowed in FSD50K_LICENSES)
        )


def _fsd50k_game(seconds: float, rng: random.Random) -> Iterator[np.ndarray | None]:
    """Gunfire, explosions, crowds, impacts, footsteps, keyboards and shouting, in random order."""
    from huggingface_hub import hf_hub_download

    def load(clip: str) -> np.ndarray | None:
        return _read(hf_hub_download(FSD50K, f"clips/dev/{clip}.wav", repo_type="dataset"))

    clips = _fsd50k_clips()
    rng.shuffle(clips)
    with ThreadPoolExecutor(DOWNLOADS) as pool:
        for i in range(0, len(clips), DOWNLOADS):  # in batches: the caller stops at its hours
            yield from pool.map(load, clips[i : i + DOWNLOADS])


def _musan_music(seconds: float, rng: random.Random) -> Iterator[np.ndarray | None]:
    """An equally long random slice of every track. Split `other`: the bench tests on `test`."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    names = HfApi().list_repo_files(MUSAN_MUSIC, repo_type="dataset")
    shards = [
        pq.ParquetFile(hf_hub_download(MUSAN_MUSIC, n, repo_type="dataset"))
        for n in sorted(names)
        if n.startswith("data/other-")
    ]
    length = int(seconds * D.SR / max(1, sum(s.metadata.num_rows for s in shards))) + 1
    for shard in shards:
        for batch in shard.iter_batches(batch_size=8, columns=["audio"]):
            for audio in batch.column("audio").to_pylist():
                if (track := D._decode(audio)) is not None:
                    at = rng.randrange(max(1, len(track) - length))
                    yield track[at : at + length]


SOURCES: dict[str, Callable[[float, random.Random], Iterator[np.ndarray | None]]] = {
    "fsd50k_game": _fsd50k_game,
    "musan_music": _musan_music,
}


def _audio_files(folder: str | Path) -> list[Path]:
    return sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in AUDIO_SUFFIXES)


def noise_problems(extra: Mapping[str, float]) -> list[str]:
    """Entries of `extra_noise` that are neither a known set nor a folder with recordings."""
    return [
        f"extra_noise {name!r} is not {' or '.join(SOURCES)}, nor a folder with audio files "
        f"({', '.join(sorted(AUDIO_SUFFIXES))})"
        for name in extra
        if name not in SOURCES and not _audio_files(name)
    ]


def _collect(clips: Iterator[np.ndarray | None], hours: float) -> np.ndarray:
    """Up to `hours` of `clips`, each at the noise pool's level."""
    room = int(hours * 3600 * D.SR)
    parts = [np.zeros(0, np.float16)]
    for clip in clips:
        if clip is None or (level := D.at_pool_level(clip)) is None:
            continue
        parts.append(level[:room])
        room -= len(parts[-1])
        if room <= 0:
            break
    return np.concatenate(parts)


def extra_noise(name: str, hours: float) -> np.ndarray:
    """Up to `hours` of a set in `SOURCES` (cached) or of a folder (read again every time, so
    added recordings are never missed)."""
    rng = random.Random(0)
    if name not in SOURCES:
        files = _audio_files(name)
        rng.shuffle(files)
        return _collect(map(_read, files), hours)
    path = D.CACHE / "pools" / f"{name}_{hours:g}h.npy"
    if not path.exists():
        logger.info("%s: downloading %g h (once)", name, hours)
        audio = _collect(SOURCES[name](hours * 3600, rng), hours)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")  # an interrupted write must not look finished
        np.save(tmp, audio)
        tmp.replace(path)
    cached: np.ndarray = np.load(path, mmap_mode="r")
    return cached


def training_noise(extra: Mapping[str, float]) -> np.ndarray:
    """The trainer's noise pool plus `extra` ({set or folder: hours}). Training samples it evenly
    by time, so each part is heard in proportion to its hours."""
    pools = {"built-in": D.noise_pool(), **{n: extra_noise(n, h) for n, h in extra.items()}}
    logger.info(
        "background noise: %s",
        ", ".join(f"{name} {len(x) / D.SR / 3600:.1f} h" for name, x in pools.items()),
    )
    return np.concatenate(list(pools.values())) if extra else pools["built-in"]
