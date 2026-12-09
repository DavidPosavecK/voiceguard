"""VoiceGuard: paired robustness evaluation of AASIST-L and LFCC-GMM.

Windows PowerShell, from C:\\voiceguard:
  .\\.venv\\Scripts\\python.exe evaluate_compression.py --bonafide 50 --per-attack 20

Requires FFmpeg in PATH and these files already produced by previous stages:
  results/aasist_eval_pilot_scores.csv
  results/lfcc_eval_pilot_scores.csv
  results/aasist_dev_threshold.json
  results/lfcc_dev_threshold.json
  trained_models/lfcc_gmm.joblib
  aasist/models/weights/AASIST-L.pth
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
AASIST = ROOT / "aasist"
DATA = ROOT / "data" / "LA" / "LA" / "ASVspoof2019_LA_eval" / "flac"
CHECKPOINT = ROOT / "trained_models" / "lfcc_gmm.joblib"
CONDITIONS = {
    "mp3_64k": ("libmp3lame", "64k", ".mp3"),
    "mp3_32k": ("libmp3lame", "32k", ".mp3"),
    "aac_64k": ("aac", "64k", ".m4a"),
}


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Nedostaje: {path}")
    return path


def load_csv(path):
    with require_file(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def check_references():
    first = load_csv(RESULTS / "aasist_eval_pilot_scores.csv")
    second = load_csv(RESULTS / "lfcc_eval_pilot_scores.csv")
    if not first or not second:
        raise ValueError("Prazne referentne CSV datoteke")
    ref1 = {r["audio_id"]: r for r in first}
    ref2 = {r["audio_id"]: r for r in second}
    if len(ref1) != len(first) or len(ref2) != len(second):
        raise ValueError("Duplicirani audio ID u ulaznim CSV datotekama")
    if ref1.keys() != ref2.keys():
        raise ValueError("Modeli prethodno nisu evaluirani na istom skupu audio ID-jeva")
    for audio_id, row in ref1.items():
        if row["label"] != ref2[audio_id]["label"]:
            raise ValueError(f"Razlicite oznake: {audio_id}")
        if row["label"] not in ("bonafide", "spoof"):
            raise ValueError(f"Neispravna oznaka: {audio_id}")
    return first


def selected_rows(reference, seed, n_bona, n_per_attack):
    grouped = defaultdict(list)
    for row in reference:
        group = "bonafide" if row["label"] == "bonafide" else row["attack"]
        grouped[group].append({k: row[k] for k in ("audio_id", "speaker_id", "attack", "label")})
    rng = random.Random(seed)
    if "bonafide" not in grouped:
        raise ValueError("Nema bonafide snimki")
    picked = []
    for group in sorted(grouped):
        pool = sorted(grouped[group], key=lambda r: r["audio_id"])
        amount = n_bona if group == "bonafide" else n_per_attack
        if len(pool) < amount:
            raise ValueError(f"Skupina {group}: trazeno {amount}, dostupno {len(pool)}")
        picked.extend(rng.sample(pool, amount))
    # Keep a stable order for comparisons and reproducibility.
    return picked


def ffmpeg_transcode(input_path, temp_dir, condition):
    codec, bitrate, ext = CONDITIONS[condition]
    encoded = temp_dir / ("compressed" + ext)
    decoded = temp_dir / "decoded.wav"
    commands = [
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
         "-i", str(input_path), "-vn", "-map_metadata", "-1",
         "-c:a", codec, "-b:a", bitrate, str(encoded)],
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
         "-i", str(encoded), "-ar", "16000", "-ac", "1",
         "-c:a", "pcm_s16le", str(decoded)],
    ]
    for command in commands:
        proc = subprocess.run(command, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg nije uspio ({condition}): {proc.stderr.strip()}")
    return decoded


def read_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if sr != 16000 or audio.ndim != 1 or len(audio) == 0:
        raise ValueError(f"Ocekuje se neprazan mono 16kHz: {path}")
    return audio


def sha256(path):
    h = hashlib.sha256()
    with require_file(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Paired audio compression robustness experiment")
    parser.add_argument("--bonafide", type=int, default=50)
    parser.add_argument("--per-attack", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conditions", nargs="+", default=["mp3_64k", "aac_64k"],
                        choices=list(CONDITIONS))
    args = parser.parse_args()
    if args.bonafide <= 0 or args.per_attack <= 0:
        parser.error("--bonafide i --per-attack moraju biti pozitivni")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Ponavljeni uvjet kompresije")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg nije u PATH-u. Provjeri: ffmpeg -version")

    from lfcc_gmm import Extractor, compute_eer

    reference = check_references()
    selected = selected_rows(reference, args.seed, args.bonafide, args.per_attack)
    RESULTS.mkdir(exist_ok=True)
    save_csv(RESULTS / "compression_manifest.csv", selected,
             ["audio_id", "speaker_id", "attack", "label"])

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(AASIST))
    from models.AASIST import Model
    from data_utils import pad

    config = json.loads(require_file(AASIST / "config" / "AASIST-L.conf").read_text())
    aasist = Model(config["model_config"]).to(device)
    aasist_weights = AASIST / "models" / "weights" / "AASIST-L.pth"
    aasist.load_state_dict(torch.load(require_file(aasist_weights),
                                      map_location=device, weights_only=True))
    aasist.eval()

    # Load this checkpoint only if it was created by our own lfcc_gmm.py training.
    lfcc_state = joblib.load(require_file(CHECKPOINT))
    lfcc = Extractor()

    asv_dev = json.loads(require_file(RESULTS / "aasist_dev_threshold.json").read_text())
    lfcc_dev = json.loads(require_file(RESULTS / "lfcc_dev_threshold.json").read_text())
    thresholds = {"aasist": float(asv_dev["threshold"]), "lfcc_gmm": float(lfcc_dev["threshold"])}

    def score_aasist(path):
        samples = read_audio(path)
        padded = pad(samples, 64600)
        tensor = torch.as_tensor(padded, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.inference_mode():
            _, out = aasist(tensor)
        return float(out[0, 1].item())

    def score_lfcc(path):
        features = lfcc.extract(path)
        features = lfcc_state["scaler"].transform(features)
        bona = lfcc_state["bonafide_gmm"].score(features)
        spoof = lfcc_state["spoof_gmm"].score(features)
        return float(bona - spoof)

    scores = []
    condition_names = ["clean"] + args.conditions
    print(f"Uredaj: {device}; broj snimki: {len(selected)}; uvjeti: {', '.join(condition_names)}", flush=True)
    with tempfile.TemporaryDirectory(prefix="voiceguard_codec_") as tmp:
        temp_dir = Path(tmp)
        for index, row in enumerate(selected, 1):
            original = require_file(DATA / (row["audio_id"] + ".flac"))
            for condition in condition_names:
                path = original if condition == "clean" else ffmpeg_transcode(original, temp_dir, condition)
                scores.append({**row, "codec": condition,
                               "aasist_score": score_aasist(path),
                               "lfcc_score": score_lfcc(path)})
            if index % 20 == 0 or index == len(selected):
                print(f"Obradeno {index}/{len(selected)} snimki", flush=True)

    save_csv(RESULTS / "compression_scores.csv", scores,
             ["audio_id", "speaker_id", "attack", "label", "codec", "aasist_score", "lfcc_score"])

    metrics = []
    attack_rates = []
    for condition in condition_names:
        subset = [r for r in scores if r["codec"] == condition]
        for model_name, col in (("AASIST-L", "aasist_score"), ("LFCC-GMM", "lfcc_score")):
            key = "aasist" if model_name == "AASIST-L" else "lfcc_gmm"
            threshold = thresholds[key]
            labels = [r["label"] for r in subset]
            model_scores = [r[col] for r in subset]
            eer, auc, _ = compute_eer(labels, model_scores)
            bonafide = [r for r in subset if r["label"] == "bonafide"]
            spoof = [r for r in subset if r["label"] == "spoof"]
            spoof_accept = sum(r[col] >= threshold for r in spoof) / len(spoof)
            bona_reject = sum(r[col] < threshold for r in bonafide) / len(bonafide)
            metrics.append({"codec": condition, "model": model_name, "n": len(subset),
                            "eer_percent": 100 * eer, "roc_auc": auc,
                            "spoof_accepted_percent": 100 * spoof_accept,
                            "bonafide_rejected_percent": 100 * bona_reject,
                            "dev_threshold": threshold})
            for attack in sorted({r["attack"] for r in spoof}):
                rows = [r for r in spoof if r["attack"] == attack]
                attack_rates.append({"codec": condition, "model": model_name,
                                     "attack": attack, "n": len(rows),
                                     "spoof_accepted_percent": 100 * sum(r[col] >= threshold for r in rows) / len(rows)})

    save_csv(RESULTS / "compression_metrics.csv", metrics,
             ["codec", "model", "n", "eer_percent", "roc_auc", "spoof_accepted_percent",
              "bonafide_rejected_percent", "dev_threshold"])
    save_csv(RESULTS / "compression_by_attack.csv", attack_rates,
             ["codec", "model", "attack", "n", "spoof_accepted_percent"])

    # Paired visualizations for the project report.
    for key, ylabel, filename in (
        ("eer_percent", "EER (%)", "compression_eer.png"),
        ("spoof_accepted_percent", "Prihvaceni spoof pokusaji (%)", "compression_spoof_acceptance.png"),
    ):
        x = np.arange(len(condition_names))
        width = 0.37
        by_model = {name: {r["codec"]: r[key] for r in metrics if r["model"] == name}
                    for name in ("AASIST-L", "LFCC-GMM")}
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x - width / 2, [by_model["AASIST-L"][c] for c in condition_names],
               width, label="AASIST-L")
        ax.bar(x + width / 2, [by_model["LFCC-GMM"][c] for c in condition_names],
               width, label="LFCC-GMM")
        ax.set_xticks(x, condition_names)
        ax.set_ylabel(ylabel)
        ax.set_title("Utjecaj kompresije - isti evaluacijski uzorci")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / filename, dpi=180)
        plt.close(fig)

    info = {"dataset": "ASVspoof 2019 LA eval", "source": "aasist_eval_pilot_scores.csv",
            "seed": args.seed, "n_bonafide": args.bonafide,
            "n_per_attack": args.per_attack, "conditions": condition_names,
            "codec_params": {k: list(CONDITIONS[k]) for k in args.conditions},
            "asv_checkpoint_sha256": sha256(aasist_weights),
            "lfcc_checkpoint_sha256": sha256(CHECKPOINT),
            "thresholds": thresholds, "torch_version": torch.__version__,
            "note": "Exploratory paired eval subset; no threshold tuning on eval. FFmpeg may introduce encoder delay; this is a compression/decode pipeline, not the official ASVspoof 2021 DF protocol."}
    (RESULTS / "compression_metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("\nREZULTATI (SVE SNIMKE SU ISTE KROZ UVJETE)")
    for r in metrics:
        print(f"{r['codec']:10s} {r['model']:9s} EER={r['eer_percent']:6.2f}%  "
              f"Spoof prihvacen={r['spoof_accepted_percent']:6.2f}%  "
              f"Bonafide odbijen={r['bonafide_rejected_percent']:6.2f}%")
    print("\nSpremljeno u C:\\voiceguard\\results: compression_scores.csv, compression_metrics.csv, "
          "compression_by_attack.csv, compression_metadata.json, compression_manifest.csv, "
          "compression_eer.png, compression_spoof_acceptance.png")


if __name__ == "__main__":
    main()
