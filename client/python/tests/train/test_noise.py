"""Extra background sounds (`extra_noise`): picking clips, hours, folders and where they go."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sf = pytest.importorskip("soundfile")

from livekit.wakeword_train import data as D  # noqa: E402
from livekit.wakeword_train import noise  # noqa: E402
from livekit.wakeword_train.config import WakeWordConfig  # noqa: E402

HOUR = 3600 * D.SR


def _wav(path: Path, seconds: float, sr: int = D.SR, level: float = 0.2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(0).standard_normal(int(seconds * sr)) * level
    sf.write(path, x, sr)
    return path


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(D, "CACHE", tmp_path / "cache")
    return tmp_path / "cache"


@pytest.fixture
def fsd50k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A tiny FSD50K on disk instead of the Hub; returns the files asked for."""
    import huggingface_hub

    cc = "http://creativecommons.org/"
    clips = {  # fname: (labels, license)
        "1": ("Gunshot_and_gunfire,Explosion", cc + "licenses/by/3.0/"),
        "2": ("Crowd", cc + "publicdomain/zero/1.0/"),
        "3": ("Explosion", cc + "licenses/by-nc/3.0/"),
        "4": ("Typing", cc + "licenses/sampling+/1.0/"),
        "5": ("Acoustic_guitar,Guitar", cc + "licenses/by/3.0/"),
    }
    root = tmp_path / "fsd50k"
    for name in clips:
        _wav(root / "clips" / "dev" / f"{name}.wav", 1.0, sr=44100)
    (root / "labels").mkdir()
    with (root / "labels" / "dev.csv").open("w", encoding="utf-8", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["fname", "labels", "mids", "split"])
        rows.writerows([name, labels, "", "train"] for name, (labels, _) in clips.items())
    (root / "metadata").mkdir()
    (root / "metadata" / "dev_clips_info_FSD50K.json").write_text(
        json.dumps({name: {"license": license} for name, (_, license) in clips.items()})
    )
    asked: list[str] = []

    def download(repo: str, name: str, repo_type: str) -> str:
        assert (repo, repo_type) == (noise.FSD50K, "dataset")
        asked.append(name)
        return str(root / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return asked


def test_fsd50k_keeps_game_sounds_free_for_commercial_use(fsd50k: list[str]) -> None:
    assert noise._fsd50k_clips() == ["1", "2"]


def test_public_sets_are_downloaded_once(cache: Path, fsd50k: list[str]) -> None:
    first = noise.extra_noise("fsd50k_game", 1)
    assert len(first) == 2 * D.SR  # all there is, at 16 kHz
    assert np.sqrt((first.astype(np.float32) ** 2).mean()) == pytest.approx(0.1, rel=0.05)
    fsd50k.clear()
    np.testing.assert_array_equal(noise.extra_noise("fsd50k_game", 1), first)
    assert not fsd50k
    assert len(noise.extra_noise("fsd50k_game", 0.5 / 3600)) == D.SR // 2  # other hours, not cached


def test_music_takes_a_slice_of_every_track(
    cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every track is heard, whatever the hours, and the bench's test tracks are left alone."""
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    def track(hz: float) -> dict[str, object]:
        out = io.BytesIO()
        sf.write(
            out,
            np.sin(np.arange(4 * D.SR) * 2 * np.pi * hz / D.SR) * 0.5,
            D.SR,
            "FLOAT",
            format="WAV",
        )
        return {"bytes": out.getvalue(), "path": "x.wav"}

    tones = {"data/other-0.parquet": [500, 1000], "data/other-1.parquet": [2000]}
    for name, hz in tones.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        pq.write_table(pa.table({"audio": [track(h) for h in hz]}), tmp_path / name)

    def download(repo: str, name: str, repo_type: str) -> str:
        assert "test" not in name
        return str(tmp_path / name)

    files = [*tones, "data/test-0.parquet", "README.md"]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda *a, **k: files)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    music = noise.extra_noise("musan_music", 3 / 3600).astype(np.float32)
    assert len(music) == 3 * D.SR
    heard = [np.abs(np.fft.rfft(second)).argmax() for second in music.reshape(3, D.SR)]
    assert heard == [500, 1000, 2000]


def test_folder_is_read_every_time(tmp_path: Path, cache: Path) -> None:
    games = tmp_path / "games"
    _wav(games / "valorant" / "a.flac", 2.0, sr=48000)
    (games / "notes.txt").write_text("not audio")
    (games / "broken.wav").write_bytes(b"RIFF")
    _wav(games / "silent.wav", 1.0, level=0.0)
    assert len(noise.extra_noise(str(games), 1)) == 2 * D.SR
    _wav(games / "b.wav", 1.0)
    assert len(noise.extra_noise(str(games), 1)) == 3 * D.SR  # the new recording is in
    assert len(noise.extra_noise(str(games), 1.5 / 3600)) == int(1.5 * D.SR)


def test_training_noise_adds_to_the_built_in_pool(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built_in = np.full(D.SR, 0.5, np.float16)
    monkeypatch.setattr(D, "noise_pool", lambda: built_in)
    assert noise.training_noise({}) is built_in
    _wav(tmp_path / "games" / "a.wav", 2.0)
    mixed = noise.training_noise({str(tmp_path / "games"): 1})
    assert mixed.dtype == np.float16 and len(mixed) == 3 * D.SR
    np.testing.assert_array_equal(mixed[: D.SR], built_in)


def test_config(tmp_path: Path) -> None:
    from livekit.wakeword_train.config import load_config

    cfg = WakeWordConfig(wakeword="hey robot", extra_noise={"fsd50k_game": 7, "games": 2.5})
    assert load_config(cfg.save(tmp_path / "a.yaml")) == cfg
    plain = WakeWordConfig(wakeword="hey robot")
    assert "extra_noise" not in plain.save(tmp_path / "b.yaml").read_text()
    with pytest.raises(ValueError, match="greater than 0"):
        WakeWordConfig(wakeword="hey robot", extra_noise={"fsd50k_game": 0})


def test_unusable_entries_stop_setup_and_train(tmp_path: Path) -> None:
    from livekit.wakeword_train import pipeline

    (tmp_path / "empty").mkdir()
    cfg = WakeWordConfig(
        wakeword="hey robot",
        data_dir=tmp_path / "data",
        extra_noise={"fsd50k_game": 1, "musan_musik": 1, str(tmp_path / "empty"): 1},
    )
    problems = [p for p in pipeline.check_environment(cfg) if "extra_noise" in p]
    assert len(problems) == 2 and "musan_musik" in problems[0] and "empty" in problems[1]
    with pytest.raises(pipeline.SetupError, match="musan_musik"):
        pipeline.run_train(cfg)


def test_training_and_calibration_hear_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both steps get the extra noise, and adding it does not ask for new speech."""
    import yaml

    from livekit.wakeword_train import encoders, export, loop, pipeline
    from livekit.wakeword_train.nn import Detector, Encoder, Head

    enc = Encoder(dim=16, d=32, layers=1, heads=2, ff=2, k=5, left=8, sub_c=8)
    det = Detector(enc, Head(16, 16, 1, n_heads=2)).eval()
    heard: dict[str, object] = {}

    def train(start: object, data: object, cfg: loop.TrainConfig, **k: object) -> Detector:
        heard["train"] = cfg.extra_noise
        return det

    def calibration_logit(*a: object, **k: object) -> float:
        heard["calibration"] = k["extra_noise"]
        return 0.0

    monkeypatch.setattr("livekit.wakeword_train.config.CACHE", tmp_path / "cache")
    monkeypatch.setattr(
        encoders, "load_pretrained", lambda _: type("E", (), {"bake": lambda s, p: det})()
    )
    monkeypatch.setattr(loop, "train", train)
    monkeypatch.setattr(loop, "calibration_logit", calibration_logit)
    monkeypatch.setattr(export, "export_streaming", lambda det, out, metadata: out)
    cfg = WakeWordConfig(
        wakeword="hey robot", phonemes=False, data_dir=tmp_path / "data", output_dir=tmp_path
    )
    out = cfg.dataset_dir / "natural"
    (out / "data").mkdir(parents=True)
    (out / "data" / "train-00000.parquet").touch()
    splits = {"train": {"n_positive": 1000, "n_adversarial": 500, "n_speech": 150}}
    (out / "bench_config.yaml").write_text(yaml.safe_dump({"splits": splits}))
    extra = {"fsd50k_game": 7.0}
    pipeline.run_train(cfg.model_copy(update={"extra_noise": extra}))
    assert heard == {"train": extra, "calibration": extra}
