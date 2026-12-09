import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data" / "LA" / "LA"
RESULTS = ROOT / "results"
AASIST_DIR = ROOT / "aasist"
sys.path.insert(0, str(AASIST_DIR))

from models.AASIST import Model  # noqa: E402
from data_utils import pad  # noqa: E402


def load_thresholds():
    paths = {
        "asv": RESULTS / "asv_dev_threshold.json",
        "cm": RESULTS / "aasist_dev_threshold.json",
    }
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Nedostaje {key} prag: {path}")
    asv_threshold = float(json.loads(paths["asv"].read_text())["threshold"])
    cm_threshold = float(json.loads(paths["cm"].read_text())["threshold"])
    return asv_threshold, cm_threshold


class VoiceGuard:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.asv_threshold, self.cm_threshold = load_thresholds()
        print(f"Uredaj: {self.device}")
        print(f"Razvojni pragovi: ASV={self.asv_threshold:.4f}, CM={self.cm_threshold:.4f}")

        self.asv = EncoderClassifier.from_hparams(
            source=(str(ROOT / "offline_models" / "ecapa") if (ROOT / "offline_models" / "ecapa" / "hyperparams.yaml").is_file() else "speechbrain/spkrec-ecapa-voxceleb"),
            savedir=str(ROOT / "pretrained_models" / "ecapa"),
            run_opts={"device": self.device},
            local_strategy=LocalStrategy.COPY,
        )

        config_path = AASIST_DIR / "config" / "AASIST-L.conf"
        with config_path.open(encoding="utf-8") as file:
            config = json.load(file)
        self.cm = Model(config["model_config"]).to(self.device)
        checkpoint = AASIST_DIR / "models" / "weights" / "AASIST-L.pth"
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.cm.load_state_dict(state)
        self.cm.eval()

    @staticmethod
    def audio(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Snimka nije pronadena: {path}")
        waveform, sr = sf.read(path, dtype="float32")
        if sr != 16000 or waveform.ndim != 1:
            raise ValueError(f"Ocekuje se mono FLAC/WAV na 16000 Hz: {path} (sr={sr})")
        if len(waveform) == 0:
            raise ValueError(f"Prazna snimka: {path}")
        return waveform

    def embedding(self, path):
        waveform = self.audio(path)
        tensor = torch.as_tensor(waveform, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            emb = self.asv.encode_batch(tensor).flatten()
        return F.normalize(emb.float(), dim=0).cpu()

    def enroll(self, paths):
        if len(paths) < 2:
            raise ValueError("Za demonstraciju registriraj korisnika s najmanje 2 snimke; preporuka: 3.")
        embs = torch.stack([self.embedding(path) for path in paths])
        return F.normalize(embs.mean(dim=0), dim=0)

    def check(self, enrolled_template, probe):
        probe_emb = self.embedding(probe)
        similarity = float(torch.dot(enrolled_template, probe_emb).item())

        waveform = self.audio(probe)
        waveform = pad(waveform, 64600)
        signal = torch.as_tensor(waveform, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            _, logits = self.cm(signal)
        cm_score = float(logits[0, 1].item())  # higher = more bona fide

        asv_accept = similarity >= self.asv_threshold
        cm_accept = cm_score >= self.cm_threshold
        return {
            "asv_score": similarity,
            "cm_score": cm_score,
            "asv_only_accept": asv_accept,
            "cm_accept": cm_accept,
            "protected_accept": asv_accept and cm_accept,
        }


def dev_demo_trials():
    protocol = BASE / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt"
    audio_dir = BASE / "ASVspoof2019_LA_dev" / "flac"
    if not protocol.is_file():
        raise FileNotFoundError(f"Nedostaje dev protokol: {protocol}")

    genuine = defaultdict(list)
    spoofs = defaultdict(list)
    for line in protocol.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        speaker, audio_id, _, attack, label = fields
        if label == "bonafide":
            genuine[speaker].append(audio_id)
        elif label == "spoof":
            spoofs[speaker].append((audio_id, attack))

    candidates = sorted(s for s in genuine if len(genuine[s]) >= 4 and len(spoofs[s]) > 0)
    if not candidates:
        raise RuntimeError("Nema dev govornika s >=4 stvarne snimke i spoof snimkom.")
    claimed = candidates[0]
    others = sorted(s for s in genuine if s != claimed and genuine[s])
    if not others:
        raise RuntimeError("Nedostaje drugi govornik za nontarget test.")

    ids = sorted(genuine[claimed])
    spoof_id, attack = sorted(spoofs[claimed])[0]
    enroll = [audio_dir / (audio_id + ".flac") for audio_id in ids[:3]]
    tests = [
        ("target", claimed, ids[3], "-"),
        ("nontarget", others[0], sorted(genuine[others[0]])[0], "-"),
        ("spoof", claimed, spoof_id, attack),
    ]
    return claimed, enroll, tests, audio_dir


def demo(guard):
    claimed, enroll_paths, tests, audio_dir = dev_demo_trials()
    print(f"\nRegistracija korisnika: {claimed}")
    print("Registracijske snimke:", ", ".join(p.stem for p in enroll_paths))
    template = guard.enroll(enroll_paths)

    RESULTS.mkdir(exist_ok=True)
    records = []
    for trial_type, source_speaker, audio_id, attack in tests:
        scores = guard.check(template, audio_dir / (audio_id + ".flac"))
        print(f"\n{trial_type.upper()}: {audio_id} (speaker={source_speaker}, attack={attack})")
        print(f"  ASV similarity: {scores['asv_score']:.4f}")
        print(f"  CM bonafide score: {scores['cm_score']:.4f}")
        print(f"  Samo ASV: {'PRIHVATI' if scores['asv_only_accept'] else 'ODBIJ'}")
        print(f"  ASV + CM: {'PRIHVATI' if scores['protected_accept'] else 'ODBIJ'}")
        records.append({
            "claimed_speaker": claimed,
            "source_speaker": source_speaker,
            "audio_id": audio_id,
            "trial_type": trial_type,
            "attack": attack,
            **scores,
        })

    outfile = RESULTS / "voiceguard_demo_results.csv"
    with outfile.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"\nRezultati spremljeni: {outfile}")
    print("NAPOMENA: 3 primjera nisu pouzdana sigurnosna evaluacija.")
    print("Podudarnost spoof speaker ID-a nije zamjena za sluzbeni ASV trial protokol.")


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard prototype: ASV vs ASV+CM")
    parser.add_argument("--enroll", nargs="+", type=Path, help="Referentne snimke istog korisnika")
    parser.add_argument("--probe", type=Path, help="Snimka za pokusaj prijave")
    args = parser.parse_args()

    if bool(args.enroll) != bool(args.probe):
        parser.error("Za vlastiti test navedi i --enroll i --probe, ili nista za demo.")
    guard = VoiceGuard()
    if args.enroll:
        template = guard.enroll(args.enroll)
        result = guard.check(template, args.probe)
        print("\nRezultat vlastitog testa:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        demo(guard)


if __name__ == "__main__":
    main()
