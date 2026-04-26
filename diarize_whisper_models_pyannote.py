#!/usr/bin/env python3

from transformers import pipeline, AutoModelForSpeechSeq2Seq, AutoProcessor
from pyannote.audio import Pipeline as DiarizationPipeline
import librosa
import numpy as np
import xml.etree.ElementTree as ET
from datetime import datetime
import os
import sys
import soundfile as sf

audio_path = "your_audio_file.mp3"
output_dir = "transcripts"
HF_TOKEN = "YOUR_HF_TOKEN_HERE"

# Get HuggingFace token at: https://huggingface.co/settings/tokens
# Accept model terms at:   https://huggingface.co/pyannote/speaker-diarization-3.1

models = {
    "rishabh": "rishabhjain16/whisper_medium_en_to_myst_pf",
    "kid": "aadel4/kid-whisper-medium-en-myst",
    "openai": "openai/whisper-medium.en"
}

if not os.path.exists(audio_path):
    print(f"Error: audio file not found: {audio_path}")
    sys.exit(1)

os.makedirs(output_dir, exist_ok=True)

hf_home = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))


def prepare_audio_for_pyannote(path, target_sr=16000, chunk_duration=10.0):
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    chunk_size = int(chunk_duration * target_sr)
    if len(audio) % chunk_size != 0:
        pad_length = chunk_size - (len(audio) % chunk_size)
        audio = np.pad(audio, (0, pad_length), mode="constant")
    temp_wav = os.path.join(output_dir, "audio_for_diarization.wav")
    sf.write(temp_wav, audio, samplerate=target_sr, format="WAV")
    return temp_wav


def generate_elan(transcripts, elan_path):
    root = ET.Element("ANNOTATION_DOCUMENT")
    root.set("AUTHOR", "")
    root.set("DATE", "")
    root.set("FORMAT", "2.8")
    root.set("VERSION", "2.8")
    root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
    root.set("xsi:noNamespaceSchemaLocation", "http://www.mpi.nl/tools/elan/EAFv2.8.xsd")

    header = ET.SubElement(root, "HEADER")
    header.set("MEDIA_FILE", "")
    header.set("TIME_UNITS", "milliseconds")

    absolute_audio_path = os.path.abspath(audio_path).replace("\\", "/")
    media_descriptor = ET.SubElement(header, "MEDIA_DESCRIPTOR")
    media_descriptor.set("MEDIA_URL", "file:///" + absolute_audio_path)
    media_descriptor.set("MIME_TYPE", "audio/x-wav")
    media_descriptor.set("RELATIVE_MEDIA_URL", "./" + os.path.basename(audio_path))

    time_order = ET.SubElement(root, "TIME_ORDER")

    time_slot_id = 1
    time_slots = {}
    for _, start, end, _ in transcripts:
        if start not in time_slots:
            time_slots[start] = f"ts{time_slot_id}"
            time_slot_id += 1
        if end not in time_slots:
            time_slots[end] = f"ts{time_slot_id}"
            time_slot_id += 1

    for time, ts_id in time_slots.items():
        time_slot = ET.SubElement(time_order, "TIME_SLOT")
        time_slot.set("TIME_SLOT_ID", ts_id)
        time_slot.set("TIME_VALUE", str(int(time * 1000)))

    linguistic_type = ET.SubElement(root, "LINGUISTIC_TYPE")
    linguistic_type.set("GRAPHIC_REFERENCES", "false")
    linguistic_type.set("LINGUISTIC_TYPE_ID", "default-lt")
    linguistic_type.set("TIME_ALIGNABLE", "true")

    tier = ET.SubElement(root, "TIER")
    tier.set("TIER_ID", "transcription")
    tier.set("LINGUISTIC_TYPE_REF", "default-lt")

    for speaker, start, end, transcript in transcripts:
        annotation = ET.SubElement(tier, "ANNOTATION")
        alignable_annotation = ET.SubElement(annotation, "ALIGNABLE_ANNOTATION")
        alignable_annotation.set("ANNOTATION_ID", f"a{time_slot_id}")
        alignable_annotation.set("TIME_SLOT_REF1", time_slots[start])
        alignable_annotation.set("TIME_SLOT_REF2", time_slots[end])
        annotation_value = ET.SubElement(alignable_annotation, "ANNOTATION_VALUE")
        annotation_value.text = f"{speaker}: {transcript}"
        time_slot_id += 1

    ET.ElementTree(root).write(elan_path, xml_declaration=True, encoding="UTF-8")


# Run diarization once
print("Running speaker diarization...")
try:
    diarization_pipeline = DiarizationPipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HF_TOKEN,
        cache_dir=hf_home
    )
    pyannote_audio_path = prepare_audio_for_pyannote(audio_path)
    diarization = diarization_pipeline(pyannote_audio_path)
    segments = [
        (speaker, segment.start, segment.end)
        for segment, _, speaker in diarization.itertracks(yield_label=True)
    ]
    print(f"Found {len(segments)} segments.")
except Exception as e:
    print(f"Diarization failed: {e}")
    sys.exit(1)

# Load audio for transcription
print("Loading audio...")
try:
    preprocessed_path = os.path.join(output_dir, "audio_for_diarization.wav")
    audio, sr = librosa.load(preprocessed_path, sr=16000)
    audio = np.array(audio, dtype=np.float32)
    print(f"Loaded {len(audio)/sr:.2f}s of audio.")
except Exception as e:
    print(f"Audio loading failed: {e}")
    sys.exit(1)

# Load shared Whisper processor
try:
    processor = AutoProcessor.from_pretrained("openai/whisper-medium.en", cache_dir=hf_home)
except Exception as e:
    print(f"Processor loading failed: {e}")
    sys.exit(1)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for name, model_name in models.items():
    print(f"Transcribing with {name} model...")
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name, cache_dir=hf_home)
        asr_pipeline = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor
        )
    except Exception as e:
        print(f"Failed to load {name}: {e}. Skipping.")
        continue

    transcripts = []
    txt_output = []

    for speaker, start, end in segments:
        segment_audio = audio[int(start * sr):int(end * sr)]
        if len(segment_audio) == 0:
            continue
        try:
            text = asr_pipeline(segment_audio)["text"]
        except Exception as e:
            text = f"[error: {e}]"
        transcripts.append((speaker, start, end, text))
        txt_output.append(f"[{start:.2f}-{end:.2f}] {speaker}: {text}")

    txt_file = os.path.join(output_dir, f"{name}_{timestamp}.txt")
    with open(txt_file, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_output))

    eaf_file = os.path.join(output_dir, f"{name}_{timestamp}.eaf")
    generate_elan(transcripts, eaf_file)

    print(f"Completed {name}: {txt_file}, {eaf_file}")
    del model
    del asr_pipeline

# Clean up temporary WAV
temp_audio = os.path.join(output_dir, "audio_for_diarization.wav")
if os.path.exists(temp_audio):
    os.remove(temp_audio)

print("Done.")
