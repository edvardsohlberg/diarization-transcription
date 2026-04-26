# diarization-transcription

A speaker-aware transcription pipeline for child speech research. Takes an audio recording, identifies who is speaking at each moment, transcribes each speaker's speech across multiple Whisper model variants, and outputs results in plain text and [ELAN](https://archive.mpi.nl/tla/elan) (`.eaf`) annotation format for linguistic analysis.

Built and iterated on Stanford's SC Shell HPC cluster. A large part of the engineering work was infrastructure — job scheduling, model caching, and environment management on compute nodes — not just the model code. See `NOTES.md` for the full debugging and design history.

---

## Audio data

The audio files used in development are **private research data** and are not included in this repository. All audio formats are excluded via `.gitignore`. Provide your own audio file and set `audio_path` at the top of whichever script you run.

---

## Architecture

### Why transcription-first?

The initial approach was diarization-first: run the diarization model, get speaker segments, slice the audio, transcribe each slice. This failed because diarization produces many short segments (often under 0.5s) that Whisper cannot transcribe reliably — every segment came back empty.

The correct approach is **transcription-first**:
1. Run Whisper on the full audio with `return_timestamps=True` → natural transcript segments
2. Run the diarization model on the same audio → per-speaker segments
3. Align via overlap scoring — assign each transcript segment to whichever speaker segment it overlaps most

This preserves Whisper's natural boundaries and avoids the short-segment problem entirely.

### Diarization backends

| Backend | Script | Requirements |
|---------|--------|--------------|
| [Picovoice Falcon](https://picovoice.ai/platform/falcon/) | `diarize_whisper_models_1.py` | `requirements_falcon.txt` + Picovoice account |
| [Pyannote](https://github.com/pyannote/pyannote-audio) | `diarize_whisper_models_pyannote.py` | `requirements_hf.txt` + HuggingFace account |

**Privacy:** Pyannote runs fully locally. Falcon requires an API key and is not fully open-source — if strict data privacy is required, use Pyannote.

### Whisper model variants

Each diarization script runs all three models and writes separate output files per model for direct comparison:

| Key | Model | Notes |
|-----|-------|-------|
| `openai` | `openai/whisper-medium.en` | General-purpose baseline |
| `rishabh` | `rishabhjain16/whisper_medium_en_to_myst_pf` | Fine-tuned on MYST child speech corpus |
| `kid` | `aadel4/kid-whisper-medium-en-myst` | Fine-tuned on MYST child speech corpus |

All three share the base processor from `openai/whisper-medium.en`. The fine-tuned models do not ship with tokenizer files, so their tokenizer cannot be loaded directly — the base tokenizer must be loaded once and passed to all pipelines.

### Baseline

`compare_whisper_models.py` runs all three Whisper variants on the full audio without speaker attribution. This was the original approach before diarization was added, and is useful for quick transcription quality comparisons.

---

## Setup

### Falcon backend

> Requires a [Picovoice account](https://console.picovoice.ai/) to obtain a Falcon access key. The free tier is sufficient for testing.

```bash
pip install -r requirements_falcon.txt
```

> **Note:** only `pvfalcon==1.0.4` is available on PyPI — versions `>=2.0.0` do not exist and will fail to install. `requirements_falcon.txt` is already pinned correctly.

Set your key in `diarize_whisper_models_1.py`:
```python
FALCON_ACCESS_KEY = "your_key_here"
```

### Pyannote backend

> Requires a [HuggingFace account](https://huggingface.co/settings/tokens) and manual acceptance of the [model license](https://huggingface.co/pyannote/speaker-diarization-3.1) before the model can be downloaded.

```bash
pip install -r requirements_hf.txt
```

Set your token in `diarize_whisper_models_pyannote.py`:
```python
HF_TOKEN = "your_token_here"
```

---

## Usage

Set `audio_path` at the top of the script, then:

```bash
# Baseline: transcription only, no diarization
python compare_whisper_models.py

# Full pipeline with Falcon diarization (recommended)
python diarize_whisper_models_1.py

# Full pipeline with Pyannote diarization
python diarize_whisper_models_pyannote.py
```

Output is written to `transcripts/` — one `.txt` and one `.eaf` per model per run:

```
transcripts/
├── openai_<timestamp>.txt
├── openai_<timestamp>.eaf
├── rishabh_<timestamp>.txt
├── rishabh_<timestamp>.eaf
├── kid_<timestamp>.txt
└── kid_<timestamp>.eaf
```

Each `.txt` line: `[start-end] SPEAKER_X: transcribed text`

Each `.eaf` is a valid ELAN annotation document with the audio linked and all segments on a single `transcription` tier.

---

## HPC deployment (Stanford SC Shell)

**Compute nodes have no internet access.** Models must be pre-downloaded to the shared filesystem cache from a login node before any job is submitted — jobs that try to download during execution will time out.

### 1. Set the cache directory

```bash
export HF_HOME=/juice6/scr6/nlp/child-child-comm/logs/hf_cache/
```

If this is not set, HuggingFace defaults to `~/.cache/huggingface` on the local home filesystem, causing cache misses inside jobs. Add it to `~/.bashrc` or set it explicitly in every session and in the SLURM script.

### 2. Pre-download all models (run once from a login node)

```bash
python -c "
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
AutoModelForSpeechSeq2Seq.from_pretrained('openai/whisper-medium.en')
AutoModelForSpeechSeq2Seq.from_pretrained('rishabhjain16/whisper_medium_en_to_myst_pf')
AutoModelForSpeechSeq2Seq.from_pretrained('aadel4/kid-whisper-medium-en-myst')
AutoProcessor.from_pretrained('openai/whisper-medium.en')
"
```

Models total roughly 2–4 GB. If a download is interrupted mid-way, the cache entry may be corrupt — delete it and re-download rather than debugging unexpected failures.

### 3. Submit

```bash
sbatch run_transcription.slurm
```

For interactive debugging:

```bash
srun --account=nlp --partition=jag-standard --gres=gpu:1 --mem=32G --cpus-per-task=4 --pty bash -c \
  "source $PWD/miniconda3/etc/profile.d/conda.sh && conda activate whisperenv && python diarize_whisper_models_1.py"
```

The conda environment must be activated *inside* the `srun` command — activating it on the login node before submitting does not carry through to the compute node.

---

## Gotchas

- **pvfalcon version:** Only `1.0.4` exists on PyPI. Already pinned in `requirements_falcon.txt`.
- **Tokenizer sharing:** Fine-tuned Whisper models don't ship with tokenizer files. Always load `AutoProcessor` from `openai/whisper-medium.en` and pass its tokenizer and feature extractor to all model pipelines.
- **Pyannote audio padding:** Pyannote requires audio length to be divisible by 160,000 samples (10s at 16 kHz). The Pyannote script handles this automatically.
- **HF_HOME inside jobs:** Must be explicitly set in the SLURM script or `srun` command — it is not inherited from the submitting shell.
- **Short diarization segments:** If using a diarization-first approach, segments under ~1 second produce empty Whisper output. The transcription-first architecture used here avoids this.

---

## Dependencies

- `transformers` — Whisper model loading and inference
- `pvfalcon` — Picovoice Falcon speaker diarization
- `pyannote.audio` — open-source speaker diarization (Pyannote backend only)
- `librosa` — audio loading and resampling
- `torch` — model inference backend
- `numpy`, `soundfile` — audio processing

---

## License

Scripts are open source. Model licenses apply separately:
- OpenAI Whisper: MIT
- Pyannote: MIT
- Picovoice Falcon: commercial (see [Picovoice terms](https://picovoice.ai/))
