#!/usr/bin/env python3

from transformers import pipeline, AutoModelForSpeechSeq2Seq, AutoProcessor
from datetime import datetime
import os

audio_path = "your_audio_file.mp3"
output_dir = "transcripts"
os.makedirs(output_dir, exist_ok=True)

models = {
    "rishabh": "rishabhjain16/whisper_medium_en_to_myst_pf",
    "kid": "aadel4/kid-whisper-medium-en-myst",
    "openai": "openai/whisper-medium.en"
}

processor = AutoProcessor.from_pretrained("openai/whisper-medium.en")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for name, model_name in models.items():
    print(f"Transcribing with {name} model...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor
    )
    output = pipe(audio_path, return_timestamps=True)
    output_file = os.path.join(output_dir, f"{name}_{timestamp}.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(output["text"])
    print(f"Saved: {output_file}")
    del model
    del pipe
