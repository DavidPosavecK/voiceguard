# VoiceGuard

VoiceGuard is a research prototype for speaker verification with synthetic
speech detection. It combines pre-trained ECAPA-TDNN (speaker verification)
and AASIST-L (anti-spoofing), with an independently trained LFCC-GMM baseline.

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.11, PyTorch | Inference and audio processing |
| SpeechBrain / ECAPA-TDNN | Speaker verification |
| AASIST-L | Synthetic speech detection |
| LFCC-GMM / scikit-learn | Comparison baseline |
| Streamlit | Local web application |
| NumPy, SoundFile, torchaudio | Audio processing |
| FFmpeg | Compression experiment (optional) |

## Installation (Windows PowerShell)

```powershell
git clone https://github.com/DavidPosavecK/voiceguard.git
cd voiceguard
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install an appropriate PyTorch CPU/CUDA distribution first if necessary:
https://pytorch.org/get-started/locally/

## Datasets and models

Audio datasets are downloaded separately and are **not included** in the repository.

| Resource | Link |
|---|---|
| ASVspoof 2019 LA | https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45 |
| SASV 2022 protocols | https://github.com/sasv-challenge/SASVC2022_Baseline |
| In-the-Wild evaluation subset | https://huggingface.co/datasets/modulate/svd-eval-in-the-wild |
| AASIST-L | https://github.com/clovaai/aasist |
| ECAPA-TDNN | https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb |

Expected ASVspoof audio layout:

```text
data/LA/LA/
├── ASVspoof2019_LA_train/flac/   # required only for retraining
├── ASVspoof2019_LA_dev/flac/
└── ASVspoof2019_LA_eval/flac/
```

The repository includes the small text protocols required for the demos.
The ECAPA-TDNN model is downloaded on first use; for an offline demo, place
its files (including `hyperparams.yaml`) in `offline_models/ecapa/`.

## Usage

Start the local web application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Verify a speaker using 16 kHz mono WAV/FLAC files:

```powershell
.\.venv\Scripts\python.exe voiceguard.py --enroll enroll1.wav enroll2.wav --probe test.wav
```

## Experiments

The included experiment scripts are optional and require the appropriate datasets.

```powershell
.\.venv\Scripts\python.exe lfcc_gmm.py train
.\.venv\Scripts\python.exe evaluate_sasv.py --split eval --per-class 500
.\.venv\Scripts\python.exe evaluate_compression.py
.\.venv\Scripts\python.exe evaluate_in_the_wild.py --check-only
.\.venv\Scripts\python.exe evaluate_in_the_wild.py
```

**Note:** Training overwrites the LFCC-GMM checkpoint. Back it up first. The
results shown in the app are previously measured pilot results, not a full
challenge benchmark.

## Notes

The repository includes core experiment scripts. Additional development-set calibration and error-analysis scripts are retained in the separate research archive for more complete reproducibility.

VoiceGuard is a research prototype, not a production authentication system.
Pre-trained models and third-party code belong to their original authors.
