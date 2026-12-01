"""EXPLORATORY, development rooms only (room2, room8, room15; the 20 tuning recordings). NOT part of the
frozen confirmation and never run on evaluation data.

Public-baseline network outputs for the scene/added-rotor-noise power ratios of analysis/snr.csv, with the
same interference realization scaled exactly as analyze.snr_one does. Each recording is processed by the
half-set family that never saw its fold. Outputs stay outside returned/.
  python snr_baseline.py render
  python snr_baseline.py infer <A|B> <seed>"""
import os, sys
from pathlib import Path
HERE = "/workspace/starss23-confirm/outputs/experiments/20261126-confirm"
os.chdir(HERE); sys.path.insert(0, HERE)
import numpy as np, soundfile as sf
import frozen, server, media
features = frozen.features
OUT = Path("/workspace/starss23-confirm/explore-snr")
LEVELS = (-5, 0, 5, 10, 20, 30)
name = lambda db: f"db{'m' if db < 0 else ''}{abs(db)}"
cfg = server.config("/workspace/starss23-confirm/server-config.json")
rows = frozen.recordings("dev")
assert len(rows) == 20 and {r["room"] for r in rows.values()} <= set(frozen.RESERVED_ROOMS)
dev = server.WORK / "media/development"
if sys.argv[1] == "render":
    for rec, row in rows.items():
        opt = frozen.settings(rec, frozen.config("dev"))
        audio, rate = features._read_audio(cfg["archives"] / "STARSS23/mic_dev.zip", row["audio_member"])
        interference, *_ = features._interference(cfg["archives"], rec, audio, rate, {**opt, "mix_to_noise_db": 15.})
        frozen15, _ = sf.read(dev / "noise/mic" / f"{rec}.wav", dtype="float32", always_2d=True)
        if not np.array_equal(audio + interference, frozen15):
            raise ValueError(f"15 dB mixture differs from the frozen rendering: {rec}")
        for db in LEVELS:
            wav = OUT / "media" / name(db) / "mic" / f"{rec}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            mixed = audio + interference * np.float32(10 ** ((15 - db) / 20))
            assert np.isfinite(mixed).all()
            sf.write(wav, mixed, rate, subtype="FLOAT")
            media.link(dev / "clean/video_360x180" / f"{rec}.mp4", OUT / "media" / name(db) / "video_360x180" / f"{rec}.mp4")
        print("rendered", rec, flush=True)
else:
    family, seed = sys.argv[2], int(sys.argv[3])
    server.bootstrap(cfg)
    names = [rec for rec in rows if rec.startswith("fold4_" if family == "A" else "fold3_")]
    tag = f"{family}_s{seed}"
    source = server.checkpoint(tag)
    model = OUT / "models" / tag / source.parent.name / source.name
    media.link(source, model)
    for db in LEVELS:
        listing = OUT / "lists" / f"S{family}_{name(db)}.txt"
        listing.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(str(OUT / "media" / name(db) / "mic" / f"{rec}.wav") + "\n" for rec in names)
        if not listing.exists():
            listing.write_text(text, encoding="utf-8")
        assert listing.read_text() == text
        output = model.parent / f"pred_{listing.stem}_0020000_speech"
        if output.exists() and {p.stem for p in output.glob("*.npy")} == set(names):
            continue
        server.command([cfg["python_avseld"], frozen.HERE / "profile_baseline.py", "run_quick.py", "-eval", "-rs", seed,
                        "-evalwt", listing, "-em", model], server.WORK / "avseld", OUT / "logs" / f"infer-{tag}-{name(db)}.log", 3600)
        if {p.stem for p in output.glob("*.npy")} != set(names):
            raise ValueError(f"Missing predictions: {tag} {db}")
    print("finished", tag, len(names), flush=True)
