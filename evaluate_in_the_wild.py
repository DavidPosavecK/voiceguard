"""VoiceGuard: external cross-dataset evaluation on Modulate's In-the-Wild subset.

From PowerShell in C:\\voiceguard:
    .\\.venv\\Scripts\\python.exe evaluate_in_the_wild.py --check-only
    .\\.venv\\Scripts\\python.exe evaluate_in_the_wild.py --limit 20
    .\\.venv\\Scripts\\python.exe evaluate_in_the_wild.py

Dataset: https://huggingface.co/datasets/modulate/svd-eval-in-the-wild
Expected structure: data/in_the_wild_eval/manifest.csv, data/in_the_wild_eval/audio/*.wav

No training, no threshold fitting, no changes to old model/result files.
This evaluates the two countermeasure detectors only, NOT full speaker verification.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "in_the_wild_eval"
RESULTS = ROOT / "results"
AASIST = ROOT / "aasist"
AASIST_CHECKPOINT = AASIST / "models" / "weights" / "AASIST-L.pth"
AASIST_CONFIG = AASIST / "config" / "AASIST-L.conf"
LFCC_CHECKPOINT = ROOT / "trained_models" / "lfcc_gmm.joblib"
AASIST_DEV_THRESHOLD = RESULTS / "aasist_dev_threshold.json"
LFCC_DEV_THRESHOLD = RESULTS / "lfcc_dev_threshold.json"
REPO_ID = "modulate/svd-eval-in-the-wild"
SEED = 42


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Nedostaje datoteka: {path}")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with require_file(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_audio_path(dataset_dir, audio_name):
    # Manifest file values are untrusted metadata: accept paths inside dataset only.
    raw = Path(audio_name)
    if not audio_name or raw.is_absolute() or raw.drive or any(p in ("..", "") for p in raw.parts):
        raise ValueError(f"Neispravna ili nesigurna audio putanja u manifestu: {audio_name!r}")
    base = dataset_dir.resolve()
    candidates = [dataset_dir / raw]
    if len(raw.parts) == 1:
        candidates.append(dataset_dir / "audio" / raw)
    for candidate in candidates:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(base):
            raise ValueError(f"Putanja izlazi iz direktorija baze: {audio_name!r}")
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"Snimka iz manifesta ne postoji: {audio_name} (u {dataset_dir})")


def load_manifest(dataset_dir):
    manifest_path = require_file(dataset_dir / "manifest.csv")
    data = []
    seen = set()
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"file", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"manifest.csv mora imati stupce {sorted(required)}; dobiveno: {reader.fieldnames}")
        for index, row in enumerate(reader, 2):
            rel = (row["file"] or "").strip()
            label = (row["label"] or "").strip().lower()
            if label not in {"bonafide", "spoof"}:
                raise ValueError(f"Redak {index}: oznaka nije bonafide/spoof: {label!r}")
            if rel in seen:
                raise ValueError(f"Duplicirana putanja u manifestu, redak {index}: {rel}")
            seen.add(rel)
            path = manifest_audio_path(dataset_dir, rel)
            data.append({
                "file": rel,
                "label": label,
                "speaker": (row.get("speaker") or "").strip(),
                "source_file": (row.get("source_file") or "").strip(),
                "path": path,
            })
    if not data:
        raise ValueError("manifest.csv je prazan")
    return data


def choose_rows(rows, limit):
    if limit is None:
        if len(rows) != 1000 or Counter(r["label"] for r in rows) != Counter({"bonafide": 500, "spoof": 500}):
            raise ValueError("Za puni eksperiment ocekujemo 1000 redaka, 500 bonafide i 500 spoof; provjeri preuzimanje")
        return sorted(rows, key=lambda x: x["file"])
    if limit < 4 or limit % 2:
        raise ValueError("--limit mora biti paran broj >= 4")
    rng = random.Random(SEED)
    selected = []
    for label in ("bonafide", "spoof"):
        pool = sorted((r for r in rows if r["label"] == label), key=lambda r: r["file"])
        count = limit // 2
        if len(pool) < count:
            raise ValueError(f"Premalo {label} snimki za --limit {limit}")
        selected.extend(rng.sample(pool, count))
    return sorted(selected, key=lambda r: r["file"])


def read_threshold(path):
    obj = json.loads(require_file(path).read_text(encoding="utf-8"))
    value = float(obj["threshold"])
    if not -1e20 < value < 1e20:
        raise ValueError(f"Nevaljani prag: {path}")
    return value


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(selected, dataset_dir, limited):
    import joblib
    import numpy as np
    import soundfile as sf
    import torch

    from lfcc_gmm import Extractor, compute_eer

    # These are the exact AASIST loading and scoring conventions already used
    # in evaluate_compression.py (AASIST-L checkpoint, bonafide logit index 1).
    sys.path.insert(0, str(AASIST))
    from models.AASIST import Model
    from data_utils import pad

    config = json.loads(require_file(AASIST_CONFIG).read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cm = Model(config["model_config"]).to(device)
    cm.load_state_dict(torch.load(require_file(AASIST_CHECKPOINT),
                                  map_location=device, weights_only=True))
    cm.eval()

    # ONLY load the locally trained, trusted checkpoint created by lfcc_gmm.py.
    lfcc_state = joblib.load(require_file(LFCC_CHECKPOINT))
    extractor = Extractor()
    thresholds = {
        "aasist_l": read_threshold(AASIST_DEV_THRESHOLD),
        "lfcc_gmm": read_threshold(LFCC_DEV_THRESHOLD),
    }

    scores = []
    print(f"Uredaj AASIST-L: {device}; LFCC: {extractor.device}; snimki: {len(selected)}", flush=True)
    print(f"Fiksni dev pragovi: AASIST-L={thresholds['aasist_l']:.6f}, "
          f"LFCC-GMM={thresholds['lfcc_gmm']:.6f}", flush=True)

    for i, row in enumerate(selected, 1):
        audio, sr = sf.read(row["path"], dtype="float32")
        if sr != 16000 or audio.ndim != 1 or len(audio) == 0:
            raise ValueError(f"Ocekuje se neprazan 16 kHz mono WAV: {row['path']} (sr={sr})")
        padded = pad(audio, 64600)
        x = torch.as_tensor(padded, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.inference_mode():
            _, logits = cm(x)
        aasist_score = float(logits[0, 1].item())

        features = extractor.extract(row["path"])
        features = lfcc_state["scaler"].transform(features)
        lfcc_score = float(lfcc_state["bonafide_gmm"].score(features)
                           - lfcc_state["spoof_gmm"].score(features))
        if not np.isfinite(aasist_score) or not np.isfinite(lfcc_score):
            raise ValueError(f"Nefinitan izlaz modela: {row['file']}")

        scores.append({
            "file": row["file"], "label": row["label"],
            "speaker": row["speaker"], "source_file": row["source_file"],
            "aasist_score": aasist_score,
            "lfcc_score": lfcc_score,
        })
        if i % 25 == 0 or i == len(selected):
            print(f"Obradeno {i}/{len(selected)}", flush=True)

    metrics = []
    for model, column in (("AASIST-L", "aasist_score"), ("LFCC-GMM", "lfcc_score")):
        thr = thresholds["aasist_l" if model == "AASIST-L" else "lfcc_gmm"]
        labels = [r["label"] for r in scores]
        numbers = [r[column] for r in scores]
        eer, auc, _ = compute_eer(labels, numbers)
        bona = [r for r in scores if r["label"] == "bonafide"]
        spoof = [r for r in scores if r["label"] == "spoof"]
        bona_rejected = sum(r[column] < thr for r in bona)
        spoof_accepted = sum(r[column] >= thr for r in spoof)
        metrics.append({
            "model": model,
            "n_total": len(scores),
            "n_bonafide": len(bona),
            "n_spoof": len(spoof),
            "eer_percent": 100 * eer,
            "roc_auc": auc,
            "dev_threshold": thr,
            "spoof_accepted_count": spoof_accepted,
            "spoof_accepted_percent": 100 * spoof_accepted / len(spoof),
            "bonafide_rejected_count": bona_rejected,
            "bonafide_rejected_percent": 100 * bona_rejected / len(bona),
        })

    suffix = f"n{len(selected)}" if limited else "full"
    prefix = f"in_the_wild_{suffix}"
    score_path = RESULTS / f"{prefix}_scores.csv"
    metric_path = RESULTS / f"{prefix}_metrics.json"
    meta_path = RESULTS / f"{prefix}_metadata.json"
    write_csv(score_path, scores,
              ["file", "label", "speaker", "source_file", "aasist_score", "lfcc_score"])
    metric_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "experiment": "Cross-corpus synthetic voice detection, no fine-tuning",
        "dataset": REPO_ID,
        "dataset_note": "Modulate evaluation subset of Mueller et al. In-the-Wild; not full original dataset",
        "dataset_manifest_sha256": sha256(dataset_dir / "manifest.csv"),
        "aasist_checkpoint_sha256": sha256(AASIST_CHECKPOINT),
        "lfcc_checkpoint_sha256": sha256(LFCC_CHECKPOINT),
        "dev_threshold_files": [str(AASIST_DEV_THRESHOLD.relative_to(ROOT)),
                                str(LFCC_DEV_THRESHOLD.relative_to(ROOT))],
        "thresholds": thresholds,
        "seed": SEED,
        "limit": len(selected) if limited else None,
        "torch_version": torch.__version__,
        "note": "Detector-only evaluation; EER derived from scores, FAR/FRR from fixed prior ASVspoof dev thresholds; no threshold fitting here. Pretraining corpus overlap has not been independently excluded.",
        "utc_created": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nREZULTATI VANJSKE EVALUACIJE")
    for r in metrics:
        print(f"{r['model']:9s} EER={r['eer_percent']:.3f}% AUC={r['roc_auc']:.4f} | "
              f"Spoof prihvacen={r['spoof_accepted_percent']:.2f}% "
              f"({r['spoof_accepted_count']}/{r['n_spoof']}) | "
              f"Bonafide odbijen={r['bonafide_rejected_percent']:.2f}% "
              f"({r['bonafide_rejected_count']}/{r['n_bonafide']})")
    print(f"\nSpremljeno: {score_path.name}, {metric_path.name}, {meta_path.name}")


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard – vanjska In-the-Wild evaluacija")
    parser.add_argument("--data", type=Path, default=DATASET,
                        help="Mapa s manifest.csv i audio/ WAV datotekama")
    parser.add_argument("--check-only", action="store_true",
                        help="Samo provjera baze bez ucitavanja modela")
    parser.add_argument("--limit", type=int, default=None,
                        help="Paran broj snimki za kratki probni test; bez toga puni skup")
    args = parser.parse_args()

    rows = load_manifest(args.data)
    counts = Counter(r["label"] for r in rows)
    speakers = len(set(r["speaker"] for r in rows if r["speaker"]))
    print(f"Manifest: {len(rows)} snimki | bonafide={counts['bonafide']} | spoof={counts['spoof']} | "
          f"govornika={speakers}")
    if args.check_only:
        print("OK: manifest, oznake, audio putanje i postojanje datoteka provjereni.")
        print("Napomena: PCM format svake datoteke provjerava se tek pri evaluaciji.")
        return

    selected = choose_rows(rows, args.limit)
    evaluate(selected, args.data, limited=args.limit is not None)


if __name__ == "__main__":
    main()
