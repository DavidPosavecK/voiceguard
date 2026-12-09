"""VoiceGuard: SASV 2022 trials, ECAPA-TDNN vs ECAPA-TDNN + AASIST-L.

Usage (PowerShell from C:\\voiceguard):
  .\\.venv\\Scripts\\python.exe evaluate_sasv.py --split dev --per-class 100
  .\\.venv\\Scripts\\python.exe evaluate_sasv.py --split eval --per-class 100
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

ROOT = Path(__file__).resolve().parent
LA = ROOT / "data" / "LA" / "LA"
SASV = ROOT / "sasv2022" / "protocols"
AASIST = ROOT / "aasist"
RESULTS = ROOT / "results"


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Nedostaje datoteka: {path}")
    return path


def read_json(path):
    return json.loads(require_file(path).read_text(encoding="utf-8"))


def read_trials(split):
    path = require_file(SASV / f"ASVspoof2019.LA.asv.{split}.gi.trl.txt")
    trials = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 4:
            raise ValueError(f"{path.name}:{number}: ocekivana 4 polja, dobiveno {parts}")
        # Stupci u sluzbenom SASV protokolu:
        # speaker_id, audio_id, attack_id (bonafide/A01...A19), trial_type
        speaker, audio_id, attack_id, trial_type = parts
        if trial_type not in {"target", "nontarget", "spoof"}:
            raise ValueError(f"Nepoznata oznaka {trial_type} u retku {number}")
        if trial_type == "spoof":
            if not (len(attack_id) == 3 and attack_id[0] == "A" and attack_id[1:].isdigit()):
                raise ValueError(f"Ocekivana oznaka napada Axx, dobiveno: {parts}")
            authenticity = "spoof"
        else:
            if attack_id != "bonafide":
                raise ValueError(f"Ocekivano bonafide za pravi govor: {parts}")
            authenticity = "bonafide"
        trials.append({
            "speaker": speaker,
            "audio_id": audio_id,
            "attack_id": attack_id,
            "authenticity": authenticity,
            "trial_type": trial_type,
        })
    return trials


def sample_trials(trials, seed, per_class):
    if per_class == 0:
        return trials, "full"
    rng = random.Random(seed)
    groups = {name: [] for name in ("target", "nontarget", "spoof")}
    for trial in trials:
        groups[trial["trial_type"]].append(trial)
    selected = []
    for key in groups:
        if len(groups[key]) < per_class:
            raise ValueError(f"U protokolu je samo {len(groups[key])} pokusaja vrste {key}")
        selected.extend(rng.sample(groups[key], per_class))
    rng.shuffle(selected)
    return selected, "pilot"


def read_enrollments(split):
    directory = LA / "ASVspoof2019_LA_asv_protocols"
    enroll = {}
    for gender in ("female", "male"):
        path = require_file(directory / f"ASVspoof2019.LA.asv.{split}.{gender}.trn.txt")
        for line_num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"{path.name}:{line_num}: ocekivana polja: spk id1,id2,...")
            speaker, comma_ids = parts
            ids = [s for s in comma_ids.split(",") if s]
            if not ids:
                raise ValueError(f"Nema registracijskih snimki: {speaker}")
            if speaker in enroll:
                raise ValueError(f"Duplikat registracije za {speaker}")
            enroll[speaker] = ids
    return enroll


def compute_eers(scores, labels):
    # Use the official SASV2022 metric implementation, not a bespoke EER approximation.
    sys.path.insert(0, str(ROOT / "sasv2022"))
    from metrics import get_all_EERs
    if len(set(labels)) != 3:
        raise ValueError("Za SASV mjerenje potrebne su tri vrste pokusaja")
    return [float(v) for v in get_all_EERs(scores, labels)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "eval"], required=True)
    parser.add_argument("--per-class", type=int, default=100,
                        help="0=svaki pokusaj iz sluzbenog protokola")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_class < 0:
        parser.error("--per-class mora biti >= 0")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    RESULTS.mkdir(exist_ok=True)

    asv_threshold = float(read_json(RESULTS / "asv_dev_threshold.json")["threshold"])
    cm_threshold = float(read_json(RESULTS / "aasist_dev_threshold.json")["threshold"])
    trials, mode = sample_trials(read_trials(args.split), args.seed, args.per_class)
    enrollments = read_enrollments(args.split)
    speakers = sorted({trial["speaker"] for trial in trials})
    missing = [speaker for speaker in speakers if speaker not in enrollments]
    if missing:
        raise RuntimeError(f"Nedostaju registracijski protokoli za govornike: {missing[:5]}")

    # Crucial: no enrollment audio ID may serve as a test utterance for that speaker.
    test_ids_by_speaker = {}
    for trial in trials:
        test_ids_by_speaker.setdefault(trial["speaker"], set()).add(trial["audio_id"])
    overlaps = {speaker: sorted(set(enrollments[speaker]) & test_ids_by_speaker[speaker])
                for speaker in speakers}
    overlaps = {speaker: ids for speaker, ids in overlaps.items() if ids}
    if overlaps:
        raise RuntimeError(f"Preklapanje enrollment/test: {dict(list(overlaps.items())[:3])}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Skup: {args.split} | nacin: {mode} | uredaj: {device}")
    print(f"Pokusaja: {len(trials)} | govornika za registraciju: {len(speakers)}")
    print(f"ASV prag: {asv_threshold:.4f} | CM prag: {cm_threshold:.4f}")

    asv_model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(ROOT / "pretrained_models" / "ecapa"),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )
    sys.path.insert(0, str(AASIST))
    from models.AASIST import Model
    from data_utils import pad
    config = read_json(AASIST / "config" / "AASIST-L.conf")
    cm_model = Model(config["model_config"]).to(device)
    cm_weights = torch.load(
        require_file(AASIST / "models" / "weights" / "AASIST-L.pth"),
        map_location=device,
        weights_only=True,
    )
    cm_model.load_state_dict(cm_weights)
    cm_model.eval()

    audio_dir = LA / f"ASVspoof2019_LA_{args.split}" / "flac"
    embedding_cache = {}
    cm_cache = {}

    def read_audio(audio_id):
        path = require_file(audio_dir / f"{audio_id}.flac")
        audio, sr = sf.read(path, dtype="float32")
        if sr != 16000 or audio.ndim != 1:
            raise ValueError(f"Ocekivan mono 16 kHz FLAC: {path}, sr={sr}, ndim={audio.ndim}")
        if len(audio) == 0:
            raise ValueError(f"Prazna snimka: {path}")
        return audio

    def get_embedding(audio_id):
        if audio_id not in embedding_cache:
            samples = read_audio(audio_id)
            tensor = torch.from_numpy(samples).unsqueeze(0).to(device)
            with torch.inference_mode():
                embedding = asv_model.encode_batch(tensor).reshape(-1).cpu()
            embedding_cache[audio_id] = F.normalize(embedding, dim=0)
        return embedding_cache[audio_id]

    def get_cm_score(audio_id):
        if audio_id not in cm_cache:
            samples = read_audio(audio_id)
            padded = pad(samples, 64600)
            tensor = torch.as_tensor(padded, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.inference_mode():
                _, output = cm_model(tensor)
            cm_cache[audio_id] = float(output[0, 1].item())
        return cm_cache[audio_id]

    # Enrollment: average embeddings from official, separate enrollment utterances.
    enrolled = {}
    for index, speaker in enumerate(speakers, 1):
        emb = [get_embedding(audio_id) for audio_id in enrollments[speaker]]
        enrolled[speaker] = F.normalize(torch.stack(emb).mean(dim=0), dim=0)
        if index % 5 == 0 or index == len(speakers):
            print(f"Registrirano govornika: {index}/{len(speakers)}")

    rows = []
    for index, trial in enumerate(trials, 1):
        asv = float(torch.dot(enrolled[trial["speaker"]], get_embedding(trial["audio_id"])).item())
        cm = get_cm_score(trial["audio_id"])
        asv_accept = asv >= asv_threshold
        cm_accept = cm >= cm_threshold
        rows.append({**trial,
                     "asv_score": asv, "cm_score": cm,
                     "asv_accept": int(asv_accept),
                     "voiceguard_accept": int(asv_accept and cm_accept)})
        if index % 50 == 0 or index == len(trials):
            print(f"Obradeno {index}/{len(trials)}")

    prefix = f"sasv_{args.split}_{mode}"
    result_path = RESULTS / f"{prefix}_scores.csv"
    with result_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Dev-only score calibration. Makes a continuous AND-fusion score whose
    # zero threshold exactly matches the deployed AND decision.
    cal_path = RESULTS / "sasv_dev_fusion_scale.json"
    if args.split == "dev":
        asv_scale = float(np.std([r["asv_score"] for r in rows]))
        cm_scale = float(np.std([r["cm_score"] for r in rows]))
        if min(asv_scale, cm_scale) <= 1e-8:
            raise RuntimeError("Nemoguce kalibrirati: standardna devijacija je nula")
        scale = {"asv_scale": asv_scale, "cm_scale": cm_scale,
                 "n_dev_trials": len(rows), "seed": args.seed,
                 "per_class": args.per_class,
                 "asv_threshold": asv_threshold, "cm_threshold": cm_threshold}
        cal_path.write_text(json.dumps(scale, indent=2), encoding="utf-8")
        asv_scale, cm_scale = scale["asv_scale"], scale["cm_scale"]
        print(f"Dev normalizacija spremljena: {cal_path}")
    else:
        scale = read_json(cal_path)
        if abs(scale["asv_threshold"] - asv_threshold) > 1e-8 or abs(scale["cm_threshold"] - cm_threshold) > 1e-8:
            raise RuntimeError("Promijenjeni pragovi: ne moze se koristiti stara dev kalibracija")
        asv_scale, cm_scale = scale["asv_scale"], scale["cm_scale"]

    keys = [r["trial_type"] for r in rows]
    asv_scores = [r["asv_score"] for r in rows]
    fused_scores = [min((r["asv_score"] - asv_threshold) / asv_scale,
                        (r["cm_score"] - cm_threshold) / cm_scale)
                    for r in rows]
    asv_eers = compute_eers(asv_scores, keys)
    fused_eers = compute_eers(fused_scores, keys)

    print("\nMJERENJA PRI FIKSNIM DEV PRAGOVIMA")
    print("Vrsta pokusaja         Samo ASV         VoiceGuard")
    summary = {}
    for kind in ("target", "nontarget", "spoof"):
        samples = [r for r in rows if r["trial_type"] == kind]
        asv_rate = sum(r["asv_accept"] for r in samples) / len(samples)
        vg_rate = sum(r["voiceguard_accept"] for r in samples) / len(samples)
        print(f"{kind:12s} ({len(samples):5d})   {100*asv_rate:8.2f}%       {100*vg_rate:8.2f}%")
        summary[kind] = {"n": len(samples), "asv_accept_percent": 100*asv_rate,
                         "voiceguard_accept_percent": 100*vg_rate}
    print("\nEER metrike (pilot nije sluzbeni rezultat punog protokola)")
    for label, scores in (("ASV", asv_eers), ("VoiceGuard", fused_eers)):
        print(f"{label:10s} SASV-EER={100*scores[0]:.3f}%  SV-EER={100*scores[1]:.3f}%  SPF-EER={100*scores[2]:.3f}%")
    print("VoiceGuard EER koristi jednostavnu AND-fuziju normaliziranih margina; nije SASV2022 nauceni baseline.")

    metrics = {"split": args.split, "mode": mode, "seed": args.seed,
               "per_class": args.per_class, "number_of_trials": len(rows),
               "asv_threshold": asv_threshold, "cm_threshold": cm_threshold,
               "fusion": "min((ASV-T_ASV)/std_ASV_dev, (CM-T_CM)/std_CM_dev)",
               "dev_fusion_scale": str(cal_path), "rates": summary,
               "asv_eer_percent": dict(zip(("sasv", "sv", "spf"), [100*x for x in asv_eers])),
               "voiceguard_eer_percent": dict(zip(("sasv", "sv", "spf"), [100*x for x in fused_eers])),
               "torch_version": torch.__version__}
    (RESULTS / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nRezultati spremljeni: {result_path}")


if __name__ == "__main__":
    main()
