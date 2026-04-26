# Development Notes

Engineering history, debugging decisions, and lessons learned. Not required to use the pipeline — see README for that.

---

## Pipeline evolution

### Version 1 — Pyannote diarization-first

Initial approach: run Pyannote, get speaker segments, slice the audio, transcribe each slice with Whisper.

**Problems encountered:**
- HuggingFace model download failures on compute nodes (no internet access)
- Tensor size mismatch in Pyannote — audio length must be divisible by 160,000 samples (10s at 16 kHz); fixed by padding before diarization
- Fine-tuned Whisper models (`kid`, `rishabh`) don't include tokenizer files — had to load base processor from `openai/whisper-medium.en` and share it across all pipelines
- `HF_HOME` defaulting to `~/.cache/huggingface` instead of the shared project directory, causing cache misses inside jobs

### Version 2 — Cached and stable

Same Pyannote approach, but with all the above fixed:
- Pre-download all models from a login node before job submission
- Explicitly set `HF_HOME` and pass `cache_dir` to all model loads
- Upgraded from `pyannote/speaker-diarization-2.1` to `3.1`
- Added audio preprocessing step to handle padding and format conversion

**Root problem discovered:** Pyannote was producing 300+ segments for a 10-minute file, many under 0.5 seconds. Whisper cannot transcribe audio that short — every segment came back empty. This is what killed the diarization-first approach.

### Version 3 — Falcon, transcription-first

Switched from Pyannote to Picovoice Falcon and flipped the pipeline order:
1. Run Whisper on the full audio → natural transcript segments with timestamps
2. Run Falcon on the same audio → per-speaker segments
3. Align via overlap scoring

This solved the empty transcript problem entirely. Whisper segments at natural speech boundaries rather than at diarization cuts, so no segment is ever too short.

---

## Key debugging moments

**Empty transcripts:** All output files were being written but contained nothing. Root cause was the short-segment issue above — not a code bug, a pipeline architecture bug.

**pvfalcon install failure:** `pip install pvfalcon>=2.0.0` fails because those versions don't exist on PyPI. Only `1.0.4` is available. Pinned in `requirements_falcon.txt`.

**Models re-downloading every run:** `HF_HOME` was set in the terminal but not exported inside the `srun` command. Compute nodes don't inherit the login shell environment. Fix: set it explicitly in the SLURM script.

**Conda env not active inside job:** Activating `whisperenv` on the login node before `srun` has no effect — the conda activation must happen inside the `srun` command string.

**Disk space errors during model download:** Models are 1–2 GB each; three models plus processor totals ~4 GB. The shared project directory had limited quota. Fix: monitor with `du -sh $HF_HOME` and clear interrupted/partial downloads before retrying.

**Pyannote `std()` warning:** `UserWarning: std(): degrees of freedom is <= 0` appears during diarization of very short audio segments. Non-critical, safe to ignore.

**Torchaudio MP3 warning:** `MPEG_LAYER_III subtype is unknown` when loading MP3 files. Harmless.

---

## Architecture decision: Falcon vs Pyannote

| | Pyannote | Falcon |
|--|---------|--------|
| License | MIT, fully open-source | Commercial, API key required |
| Privacy | Fully local inference | Likely local, not fully auditable |
| Integration | More complex, requires audio preprocessing | Simpler, processes file directly |
| Output | Dense, many short segments | Cleaner segment boundaries |
| Cost | Free | Free tier available, usage-based beyond |

Falcon was chosen for the final pipeline because of simpler integration and cleaner output. For strict research data privacy requirements, Pyannote is the safer choice.

---

## Bottleneck analysis (Pyannote version)

When profiling the Pyannote pipeline on a 10-minute file:

1. **Diarization inference** — dominant cost, runs over the full audio, not cached between runs even when model weights are cached. Model caching avoids downloading and loading weights, not forward passes.
2. **Segment explosion** — 314 segments for 10 minutes means 314 Whisper inference calls, most of which return empty results.
3. **Intermediate WAV file** — audio was written to disk as WAV for Pyannote, then reloaded for transcription. Unnecessary disk I/O, worse on a network-mounted filesystem.
4. **CPU-only execution** — both Pyannote and Whisper ran on CPU during development. GPU would give roughly 5–10× speedup on diarization.

The transcription-first Falcon pipeline avoids issues 1–3. GPU acceleration remains a potential improvement.
