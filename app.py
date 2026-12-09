"""VoiceGuard Streamlit demonstracija.

Pokretanje iz C:\\voiceguard:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py
"""

import csv
import json
import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from voiceguard import ROOT, BASE, RESULTS, VoiceGuard, dev_demo_trials


st.set_page_config(page_title="VoiceGuard | Biometrijska prijava", page_icon="🔐", layout="wide")
st.title("VoiceGuard")
st.caption("Istraživački prototip: provjera identiteta govornika + detekcija sintetičkog govora")


@st.cache_resource(show_spinner="Učitavam ECAPA-TDNN i AASIST-L...")
def load_guard():
    """Ucitava modele jednom po pokrenutoj aplikaciji."""
    return VoiceGuard()


def save_audio(upload, directory: Path, prefix: str) -> Path:
    """Kopira upload u privremenu datoteku, bez trajnog spremanja audija."""
    ext = Path(upload.name).suffix.lower()
    if ext not in (".wav", ".flac"):
        raise ValueError(f"Nije podržana datoteka: {upload.name}. Koristi WAV ili FLAC.")
    path = directory / f"{prefix}{ext}"
    path.write_bytes(upload.getvalue())
    return path


# Odabir demonstracije iz VEC IZMJERENIH SASV eval rezultata.
# Koristimo sluzbeni SASV trial i enrollment protokol, a ne govor koji
# slucajno ima jednak speaker ID kao snimka napada.
def stopped_attack_cases():
    csv_path = RESULTS / "sasv_eval_pilot_scores.csv"
    if not csv_path.is_file():
        return []

    required = {
        "speaker", "audio_id", "attack_id", "trial_type",
        "asv_accept", "voiceguard_accept", "asv_score", "cm_score",
    }
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or []):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(f"Nedostaju stupci u {csv_path.name}: {missing}")
        cases = []
        seen = set()
        for row in reader:
            if not (row["trial_type"] == "spoof" and
                    row["asv_accept"] == "1" and
                    row["voiceguard_accept"] == "0"):
                continue
            # Dodatna zastita od neispravnih putanja u CSV-u.
            if not re.fullmatch(r"LA_[0-9]+", row["speaker"]):
                continue
            if not re.fullmatch(r"LA_E_[0-9]+", row["audio_id"]):
                continue
            if not re.fullmatch(r"A[0-9]{2}", row["attack_id"]):
                continue
            key = (row["speaker"], row["audio_id"], row["attack_id"])
            if key in seen:
                continue
            seen.add(key)
            row["asv_score"] = float(row["asv_score"])
            row["cm_score"] = float(row["cm_score"])
            cases.append(row)

    # Fiksni redoslijed; izbor je ponovljiv i nije napravljen promjenom pragova.
    return sorted(cases, key=lambda x: (x["speaker"], x["audio_id"]))


def official_sasv_paths(case):
    """Potvrdi trial u sluzbenom protokolu i pronadi njegove enrollment snimke."""
    trial_path = ROOT / "sasv2022" / "protocols" / "ASVspoof2019.LA.asv.eval.gi.trl.txt"
    if not trial_path.is_file():
        raise FileNotFoundError(f"Nema SASV evaluacijskog protokola: {trial_path}")

    expected = (case["speaker"], case["audio_id"], case["attack_id"], "spoof")
    official = False
    with trial_path.open(encoding="utf-8") as file:
        for line in file:
            if tuple(line.split()) == expected:
                official = True
                break
    if not official:
        raise ValueError("Odabrani pokusaj nije potvrden u sluzbenom SASV eval protokolu.")

    protocols_dir = BASE / "ASVspoof2019_LA_asv_protocols"
    enrollment_ids = None
    for gender in ("female", "male"):
        path = protocols_dir / f"ASVspoof2019.LA.asv.eval.{gender}.trn.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Nedostaje enrollment protokol: {path}")
        with path.open(encoding="utf-8") as file:
            for line in file:
                parts = line.split()
                if len(parts) == 2 and parts[0] == case["speaker"]:
                    if enrollment_ids is not None:
                        raise ValueError("Dvostruki enrollment zapis za istog govornika.")
                    enrollment_ids = [audio_id for audio_id in parts[1].split(",") if audio_id]

    if not enrollment_ids or len(enrollment_ids) < 2:
        raise ValueError(f"Nisu pronadene registracijske snimke za {case['speaker']}.")
    if case["audio_id"] in enrollment_ids:
        raise ValueError("Testna snimka nalazi se u registracijskom skupu!")
    # Ne pretpostavljamo da je svaki ID iz sluzbenoga enrollment protokola
    # tocno oblika LA_E_<broj>. SASV evaluacijska skripta prihvaca ID-jeve
    # iz protokola i provjerava postoje li odgovarajuce FLAC datoteke.
    # Ovdje jednako cinimo, uz zabranu putanja i posebnih znakova.
    audio_dir = BASE / "ASVspoof2019_LA_eval" / "flac"
    ids_to_check = [*enrollment_ids, case["audio_id"]]
    for audio_id in ids_to_check:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", audio_id):
            raise ValueError(f"Neispravan audio ID u protokolu: {audio_id!r}")

    enroll_paths = [audio_dir / f"{item}.flac" for item in enrollment_ids]
    probe_path = audio_dir / f"{case['audio_id']}.flac"
    for path in [*enroll_paths, probe_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Nedostaje snimka iz sluzbenog protokola: {path}")
    return enroll_paths, probe_path


def result_view(scores: dict, asv_threshold=None, cm_threshold=None) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Sličnost govornika (ASV)", f"{scores['asv_score']:.4f}")
        st.caption(f"Prag: {asv_threshold:.4f} (dev)" if asv_threshold is not None else "Prag iz razvojnog skupa")
    with c2:
        st.metric("Autentičnost govora (CM)", f"{scores['cm_score']:.4f}")
        st.caption((f"Prag: {cm_threshold:.4f} (dev). " if cm_threshold is not None else "") + "Sirovi rezultat, ne postotak pouzdanosti.")

    if scores["protected_accept"]:
        st.success("VoiceGuard: PRIJAVA PRIHVAĆENA")
    else:
        st.error("VoiceGuard: PRIJAVA ODBIJENA")

    st.write(
        f"**Samo ASV:** {'PRIHVATI' if scores['asv_only_accept'] else 'ODBIJ'}  "
        f"| **CM:** {'PROLAZI' if scores['cm_accept'] else 'NE PROLAZI'}  "
        f"| **ASV + CM:** {'PRIHVATI' if scores['protected_accept'] else 'ODBIJ'}"
    )


with st.sidebar:
    st.header("Modeli")
    if st.button("Učitaj modele", use_container_width=True):
        try:
            load_guard()
            st.success("Modeli su spremni.")
        except Exception as exc:
            st.error(f"Učitavanje nije uspjelo: {exc}")
    st.info("Potrebni su WAV/FLAC, mono, 16 kHz. Pragovi su preuzeti iz spremljenih razvojnih mjerenja.")
    st.caption("Snimke učitane u aplikaciju nisu trajno pohranjene. Registracijski predložak ostaje samo u memoriji sesije.")

login_tab, demo_tab, results_tab = st.tabs(["Prijava vlastitim snimkama", "Primjeri iz ASVspoofa", "Eksperimentalni rezultati"])

with login_tab:
    st.subheader("Registracija govornika")
    name = st.text_input("Oznaka korisnika", value="Korisnik 01")
    enroll_files = st.file_uploader(
        "Učitaj 2 ili više registracijskih snimki istog govornika (preporučeno 3)",
        type=["wav", "flac"],
        accept_multiple_files=True,
        key="enroll_files",
    )
    if st.button("Registriraj korisnika", type="primary"):
        if len(enroll_files) < 2:
            st.warning("Potrebne su najmanje dvije registracijske snimke.")
        else:
            try:
                guard = load_guard()
                with TemporaryDirectory(prefix="voiceguard_enroll_") as td:
                    directory = Path(td)
                    files = [save_audio(f, directory, f"enroll_{i:02d}") for i, f in enumerate(enroll_files)]
                    template = guard.enroll(files)
                st.session_state["vg_template"] = template
                st.session_state["vg_user"] = name.strip() or "Korisnik"
                st.session_state.pop("vg_result", None)
                st.success(f"Registriran korisnik: {st.session_state['vg_user']} ({len(enroll_files)} snimki).")
            except Exception as exc:
                st.error(f"Registracija nije uspjela: {exc}")

    if "vg_template" in st.session_state:
        st.info(f"Aktivna registracija: {st.session_state.get('vg_user', 'Korisnik')}")
        if st.button("Ukloni registraciju iz memorije"):
            st.session_state.pop("vg_template", None)
            st.session_state.pop("vg_user", None)
            st.session_state.pop("vg_result", None)
            st.rerun()

    st.divider()
    st.subheader("Pokušaj prijave")
    probe = st.file_uploader("Nova snimka za provjeru", type=["wav", "flac"], key="probe_file")
    if st.button("Provjeri prijavu", disabled=("vg_template" not in st.session_state or probe is None)):
        try:
            guard = load_guard()
            with TemporaryDirectory(prefix="voiceguard_probe_") as td:
                probe_path = save_audio(probe, Path(td), "probe")
                scores = guard.check(st.session_state["vg_template"], probe_path)
            st.session_state["vg_result"] = scores
            st.session_state["vg_thresholds"] = (guard.asv_threshold, guard.cm_threshold)
            st.session_state["vg_result_probe_digest"] = hashlib.sha256(probe.getvalue()).hexdigest()
        except Exception as exc:
            st.error(f"Provjera nije uspjela: {exc}")
    if (
        "vg_result" in st.session_state
        and probe is not None
        and st.session_state.get("vg_result_probe_digest") == hashlib.sha256(probe.getvalue()).hexdigest()
    ):
        result_view(st.session_state["vg_result"], *st.session_state.get("vg_thresholds", (None, None)))

with demo_tab:
    st.subheader("Tri primjera iz ASVspoof 2019 LA dev skupa")
    st.write("Testiramo pravog govornika, drugog govornika i jedan označeni sintetički uzorak koristeći postojeći `voiceguard.py`.")
    if st.button("Pokreni tri primjera", key="run_asvspoof"):
        try:
            guard = load_guard()
            claimed, enroll_paths, tests, audio_dir = dev_demo_trials()
            template = guard.enroll(enroll_paths)
            samples = []
            for kind, source_speaker, audio_id, attack in tests:
                result = guard.check(template, audio_dir / (audio_id + ".flac"))
                samples.append({"vrsta": kind, "audio_id": audio_id, "govornik": source_speaker, "napad": attack, "scores": result})
            st.session_state["vg_demo"] = {"claimed": claimed, "samples": samples, "thresholds": (guard.asv_threshold, guard.cm_threshold)}
        except Exception as exc:
            st.error(f"Demonstracija nije uspjela: {exc}")
    if "vg_demo" in st.session_state:
        demo = st.session_state["vg_demo"]
        st.caption(f"Registrirani govornik: {demo['claimed']}")
        for row in demo["samples"]:
            with st.expander(f"{row['vrsta'].upper()} — {row['audio_id']}", expanded=True):
                st.write(f"Govornik iz oznake: `{row['govornik']}` | Napad: `{row['napad']}`")
                result_view(row["scores"], *demo.get("thresholds", (None, None)))
    st.warning("Ova tri primjera služe samo za demonstraciju. Podudaranje ID-ja govornika sintetičke snimke nije zamjena za službeni SASV protokol.")

    st.divider()
    st.subheader("Napad koji VoiceGuard zaustavlja")
    st.write(
        "Ovdje biramo stvarni `spoof` pokušaj iz spremljene **SASV eval** evaluacije "
        "koji je obični ASV prihvatio, a VoiceGuard odbio. Pri pokretanju se oba "
        "modela ponovno izvršavaju nad istim probnim zapisom, koristeći **službene** "
        "registracijske snimke ciljanog govornika."
    )
    try:
        stopped_cases = stopped_attack_cases()
    except (OSError, ValueError) as exc:
        stopped_cases = []
        st.error(f"Nije moguće pročitati SASV rezultate: {exc}")

    if not stopped_cases:
        st.info(
            "Nema odgovarajućeg pokušaja u `results/sasv_eval_pilot_scores.csv`. "
            "Prvo pokreni `evaluate_sasv.py --split eval --per-class 500`."
        )
    else:
        st.caption(
            f"Pronađeno {len(stopped_cases)} zaustavljenih napada u spremljenom "
            "evaluacijskom podskupu. Izbor primjera je naknadni prikaz rezultata, "
            "a ne novo neovisno mjerenje."
        )
        chosen_index = st.selectbox(
            "Odaberi potvrđeni pokušaj napada",
            options=list(range(min(len(stopped_cases), 30))),
            format_func=lambda i: (
                f"{stopped_cases[i]['attack_id']} · "
                f"{stopped_cases[i]['audio_id']} · "
                f"ciljani govornik {stopped_cases[i]['speaker']}"
            ),
            key="stopped_attack_index",
        )
        chosen = stopped_cases[chosen_index]
        key = (chosen["speaker"], chosen["audio_id"], chosen["attack_id"])
        if st.button("Pokreni zaustavljeni napad", type="primary", key="run_stopped_attack"):
            try:
                enroll_paths, probe_path = official_sasv_paths(chosen)
                guard = load_guard()
                with st.spinner("Registracija službenih snimki i provjera pokušaja..."):
                    template = guard.enroll(enroll_paths)
                    scores = guard.check(template, probe_path)
                st.session_state["stopped_attack_result"] = {
                    "key": key,
                    "scores": scores,
                    "asv_threshold": guard.asv_threshold,
                    "cm_threshold": guard.cm_threshold,
                    "stored_asv": chosen["asv_score"],
                    "stored_cm": chosen["cm_score"],
                    "n_enrollment": len(enroll_paths),
                }
            except Exception as exc:
                st.error(f"Ponovna demonstracija nije uspjela: {exc}")

        shown = st.session_state.get("stopped_attack_result")
        if shown and shown["key"] == key:
            st.caption(
                f"Ciljani korisnik: `{key[0]}` · Napad: `{key[2]}` · "
                f"Registracijske snimke: {shown['n_enrollment']}"
            )
            result_view(shown["scores"], shown["asv_threshold"], shown["cm_threshold"])
            a, b = st.columns(2)
            if shown["scores"]["asv_only_accept"]:
                a.error("Samo ASV: sintetički napad prihvaćen")
            else:
                a.info("Samo ASV: sintetički napad odbijen")
            if shown["scores"]["protected_accept"]:
                b.error("VoiceGuard: napad prihvaćen")
            else:
                b.success("VoiceGuard: sintetički napad odbijen")

            if (abs(shown["scores"]["asv_score"] - shown["stored_asv"]) > 0.002 or
                abs(shown["scores"]["cm_score"] - shown["stored_cm"]) > 0.05):
                st.warning(
                    "Ponovno izračunati rezultati razlikuju se od spremljenih SASV rezultata. "
                    "Provjerite težine modela, registracijski protokol i predobradu."
                )
            if not (shown["scores"]["asv_only_accept"] and
                    not shown["scores"]["protected_accept"]):
                st.warning(
                    "Ovaj pokušaj pri ponovljenom izvođenju nema očekivanu kombinaciju odluka. "
                    "Prikazani su stvarni novi rezultati, bez zamjene odluka."
                )
    st.caption(
        "Demonstracija se oslanja na službene SASV eval trial/enrollment protokole i "
        "već izračunate pilot-rezultate. Naknadni odabir primjera nije dodatna statistička potvrda."
    )

with results_tab:
    st.subheader("SASV pilot-evaluacija")
    metrics_path = RESULTS / "sasv_eval_pilot_metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            st.caption(f"Skup: {metrics.get('split', '?')} | Pokušaji: {metrics.get('number_of_trials', '?')} | Način: {metrics.get('mode', '?')}")
            for kind, label in (("target", "Legitimni korisnici"), ("nontarget", "Drugi govornici"), ("spoof", "Sintetički napadi")):
                data = metrics.get("rates", {}).get(kind)
                if data:
                    a, b = st.columns(2)
                    a.metric(f"{label}: samo ASV", f"{data['asv_accept_percent']:.2f} %")
                    b.metric(f"{label}: VoiceGuard", f"{data['voiceguard_accept_percent']:.2f} %")
            st.write("**SASV EER (%)**")
            a, b = st.columns(2)
            a.metric("Samo ASV", f"{metrics['asv_eer_percent']['sasv']:.2f} %")
            b.metric("VoiceGuard", f"{metrics['voiceguard_eer_percent']['sasv']:.2f} %")
            st.caption("Pilot na podskupu; ovo nije službena ocjena na punom SASV protokolu.")
        except Exception as exc:
            st.warning(f"Nije moguće pročitati SASV rezultate: {exc}")
    else:
        st.info("Nisu pronađeni rezultati `results/sasv_eval_pilot_metrics.json`.")

    st.subheader("Grafovi")
    for filename, title in (
        ("aasist_dev_roc.png", "AASIST-L: ROC dev"),
        ("aasist_eval_pilot_attacks.png", "AASIST-L: napadi A07–A19"),
        ("compression_eer.png", "Kompresija: EER"),
        ("compression_spoof_acceptance.png", "Kompresija: prihvaćeni napadi"),
    ):
        path = RESULTS / filename
        if path.is_file():
            st.image(str(path), caption=title, use_container_width=True)

st.divider()
st.caption("VoiceGuard je istraživački prototip, nije certificiran autentifikacijski sustav. Za ozbiljne sigurnosne odluke rezultati na pilot-podskupovima nisu dovoljni.")
