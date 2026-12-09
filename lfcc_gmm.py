"""VoiceGuard: reproducible LFCC + two-class GMM pilot.

Usage (PowerShell, from C:\\voiceguard):
  .\\.venv\\Scripts\\python.exe lfcc_gmm.py train
  .\\.venv\\Scripts\\python.exe lfcc_gmm.py score --split dev --reference results\\aasist_dev_scores.csv
  .\\.venv\\Scripts\\python.exe lfcc_gmm.py score --split eval --reference results\\aasist_eval_pilot_scores.csv

Research note: This is a lightweight LFCC-GMM *adaptation*, not the official
ASVspoof 2021 baseline configuration (which can use different features/models).
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import sklearn
import soundfile as sf
import torch
import torchaudio
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data" / "LA" / "LA"
PROTOCOLS = BASE / "ASVspoof2019_LA_cm_protocols"
RESULTS = ROOT / "results"
MODELS = ROOT / "trained_models"
CHECKPOINT = MODELS / "lfcc_gmm.joblib"
SEED = 42
TARGET_LEN = 64600
MAX_FRAMES = 64


def rows_for(split):
    filenames = {
        "train": "ASVspoof2019.LA.cm.train.trn.txt",
        "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
        "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
    }
    path = PROTOCOLS / filenames[split]
    if not path.is_file():
        raise FileNotFoundError(f"Nedostaje protokol: {path}")
    result = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Neocekivan zapis protokola: {line.strip()}")
            speaker, audio_id, _, attack, label = parts
            if label not in {"bonafide", "spoof"}:
                raise ValueError(f"Neocekivana oznaka: {label}")
            if audio_id in result:
                raise ValueError(f"Duplicirani audio ID: {audio_id}")
            result[audio_id] = {
                "audio_id": audio_id,
                "speaker_id": speaker,
                "attack": attack,
                "label": label,
            }
    return result


def audio_folder(split):
    return BASE / f"ASVspoof2019_LA_{split}" / "flac"


class Extractor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=16000,
            n_filter=40,
            n_lfcc=20,
            log_lf=True,
            speckwargs={
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 160,
                "center": True,
            },
        ).to(self.device)

    def extract(self, path):
        if not path.is_file():
            raise FileNotFoundError(f"Nedostaje snimka: {path}")
        wave, sr = sf.read(path, dtype="float32")
        if sr != 16000 or wave.ndim != 1 or len(wave) == 0:
            raise ValueError(f"Ocekuje se neprazan mono 16 kHz FLAC: {path}")
        if len(wave) < TARGET_LEN:
            wave = np.tile(wave, (TARGET_LEN // len(wave)) + 1)
        wave = np.ascontiguousarray(wave[:TARGET_LEN])

        x = torch.from_numpy(wave).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            c = self.lfcc(x)
            delta = torchaudio.functional.compute_deltas(c)
            delta2 = torchaudio.functional.compute_deltas(delta)
            feat = torch.cat([c, delta, delta2], dim=1)
            feat = feat.squeeze(0).transpose(0, 1).cpu().numpy()

        indices = np.linspace(0, len(feat) - 1,
                              min(MAX_FRAMES, len(feat)), dtype=int)
        feat = feat[indices].astype(np.float32, copy=False)
        if not np.isfinite(feat).all():
            raise ValueError(f"Nefinitne LFCC znacajke: {path}")
        return feat


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def train(args):
    rng = np.random.default_rng(SEED)
    protocol = rows_for("train")
    bona = sorted((r for r in protocol.values() if r["label"] == "bonafide"),
                  key=lambda r: r["audio_id"])
    attack_groups = defaultdict(list)
    for r in protocol.values():
        if r["label"] == "spoof":
            attack_groups[r["attack"]].append(r)

    if len(bona) < args.bonafide:
        raise ValueError(f"Nema {args.bonafide} bonafide snimki u train skupu")
    selected_bona = [bona[int(i)] for i in rng.choice(
        len(bona), size=args.bonafide, replace=False)]
    selected_spoof = []
    for attack in sorted(attack_groups):
        group = sorted(attack_groups[attack], key=lambda r: r["audio_id"])
        if len(group) < args.spoof_per_attack:
            raise ValueError(f"Napad {attack} nema {args.spoof_per_attack} snimki")
        selected_spoof.extend(group[int(i)] for i in rng.choice(
            len(group), size=args.spoof_per_attack, replace=False))

    selected = selected_bona + selected_spoof
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    write_csv(RESULTS / "lfcc_train_manifest.csv", selected,
              ["audio_id", "speaker_id", "attack", "label"])

    extractor = Extractor()
    print(f"LFCC uredaj: {extractor.device}", flush=True)
    print(f"Train: {len(selected_bona)} bonafide + {len(selected_spoof)} spoof", flush=True)

    x_bona, x_spoof = [], []
    for i, row in enumerate(selected, 1):
        features = extractor.extract(audio_folder("train") / (row["audio_id"] + ".flac"))
        (x_bona if row["label"] == "bonafide" else x_spoof).append(features)
        if i % 100 == 0:
            print(f"LFCC izdvojeno: {i}/{len(selected)}", flush=True)

    x_bona = np.concatenate(x_bona, axis=0)
    x_spoof = np.concatenate(x_spoof, axis=0)
    scaler = StandardScaler().fit(np.concatenate([x_bona, x_spoof], axis=0))
    x_bona = scaler.transform(x_bona)
    x_spoof = scaler.transform(x_spoof)

    print("Treniram bonafide GMM ...", flush=True)
    bona_gmm = GaussianMixture(
        n_components=args.components, covariance_type="diag",
        reg_covar=1e-4, max_iter=60, random_state=SEED,
        init_params="kmeans", n_init=1,
    ).fit(x_bona)
    print("Treniram spoof GMM ...", flush=True)
    spoof_gmm = GaussianMixture(
        n_components=args.components, covariance_type="diag",
        reg_covar=1e-4, max_iter=60, random_state=SEED,
        init_params="kmeans", n_init=1,
    ).fit(x_spoof)

    joblib.dump({
        "scaler": scaler, "bonafide_gmm": bona_gmm,
        "spoof_gmm": spoof_gmm,
    }, CHECKPOINT)
    metadata = {
        "method": "LFCC (20 static + delta + delta2) + 2 GMM, diagonal covariance",
        "is_official_asvspoof_baseline": False,
        "seed": SEED, "bonafide_train_clips": len(selected_bona),
        "spoof_train_clips": len(selected_spoof),
        "gmm_components": args.components,
        "frames_per_clip": MAX_FRAMES, "audio_samples": TARGET_LEN,
        "train_protocol": "ASVspoof2019.LA.cm.train.trn.txt",
        "torch": torch.__version__, "torchaudio": torchaudio.__version__,
        "sklearn": sklearn.__version__, "device": str(extractor.device),
    }
    (RESULTS / "lfcc_train_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"MODEL SPREMLJEN: {CHECKPOINT}", flush=True)


def compute_eer(labels, scores):
    y = np.asarray([1 if x == "bonafide" else 0 for x in labels])
    s = np.asarray(scores, dtype=float)
    fpr, tpr, thresholds = roc_curve(y, s)
    fnr = 1 - tpr
    cross = np.flatnonzero(fpr >= fnr)
    if len(cross) == 0:
        raise ValueError("Nije moguce izracunati EER")
    i = int(cross[0])
    if i == 0:
        eer = float(fpr[0])
    else:
        j = i - 1
        diff_j = fpr[j] - fnr[j]
        diff_i = fpr[i] - fnr[i]
        frac = -diff_j / (diff_i - diff_j) if diff_i != diff_j else 0.0
        eer = float(fpr[j] + frac * (fpr[i] - fpr[j]))
    # The nearest discrete dev threshold is an operating point, not the EER itself.
    candidates = [(abs(float(fpr[k] - fnr[k])), float(fpr[k] + fnr[k]),
                   float(thresholds[k]))
                  for k in range(len(thresholds)) if np.isfinite(thresholds[k])]
    threshold = min(candidates)[2]
    return eer, float(roc_auc_score(y, s)), threshold


def score(args):
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("Prvo treniraj model: lfcc_gmm.py train")
    if not args.reference.is_file():
        raise FileNotFoundError(f"Nedostaje AASIST manifest: {args.reference}")
    # Load ONLY checkpoints made by your own training script; joblib uses pickle.
    state = joblib.load(CHECKPOINT)
    extractor = Extractor()
    protocol = rows_for(args.split)
    with args.reference.open(newline="", encoding="utf-8") as f:
        reference = list(csv.DictReader(f))
    if not reference:
        raise ValueError("Prazan reference CSV")

    rows = []
    seen = set()
    for i, ref in enumerate(reference, 1):
        audio_id = ref["audio_id"]
        if audio_id in seen:
            raise ValueError(f"Duplicirani audio ID u reference CSV: {audio_id}")
        seen.add(audio_id)
        if audio_id not in protocol:
            raise ValueError(f"{audio_id} ne pripada skupu {args.split}")
        row = protocol[audio_id]
        if "label" in ref and ref["label"] != row["label"]:
            raise ValueError(f"Razlicite oznake za {audio_id}")
        feat = extractor.extract(audio_folder(args.split) / (audio_id + ".flac"))
        norm = state["scaler"].transform(feat)
        score = (state["bonafide_gmm"].score(norm)
                 - state["spoof_gmm"].score(norm))
        rows.append({**row, "score": float(score)})
        if i % 100 == 0:
            print(f"Obradeno {i}/{len(reference)}", flush=True)

    if args.split == "dev":
        out = RESULTS / "lfcc_dev_scores.csv"
    else:
        out = RESULTS / "lfcc_eval_pilot_scores.csv"
    write_csv(out, rows, ["audio_id", "speaker_id", "attack", "label", "score"])

    eer, auc, threshold_at_eer = compute_eer(
        [r["label"] for r in rows], [r["score"] for r in rows])
    print(f"EER: {eer * 100:.3f}%", flush=True)
    print(f"ROC AUC: {auc:.4f}", flush=True)

    if args.split == "dev":
        (RESULTS / "lfcc_dev_threshold.json").write_text(
            json.dumps({"threshold": threshold_at_eer}, indent=2),
            encoding="utf-8")
        print(f"Dev prag spremljen: {threshold_at_eer:.4f}")
    else:
        threshold_path = RESULTS / "lfcc_dev_threshold.json"
        if not threshold_path.is_file():
            raise FileNotFoundError("Prvo pokreni score --split dev radi praga")
        threshold = json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"]
        bona = [r for r in rows if r["label"] == "bonafide"]
        spoof = [r for r in rows if r["label"] == "spoof"]
        far = sum(r["score"] >= threshold for r in spoof) / len(spoof)
        frr = sum(r["score"] < threshold for r in bona) / len(bona)
        print(f"FAR (fiksni dev prag): {far * 100:.3f}%")
        print(f"FRR (fiksni dev prag): {frr * 100:.3f}%")
    print(f"Rezultati spremljeni: {out}")


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard LFCC-GMM experiment")
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--bonafide", type=int, default=1200)
    tr.add_argument("--spoof-per-attack", type=int, default=200)
    tr.add_argument("--components", type=int, default=16)
    sc = sub.add_parser("score")
    sc.add_argument("--split", choices=["dev", "eval"], required=True)
    sc.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
