#!/bin/bash
#SBATCH --job-name=whisper_transcribe
#SBATCH --output=logs/output_%j.txt
#SBATCH --error=logs/error_%j.txt
#SBATCH --account=nlp
#SBATCH --partition=jag-standard
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00

source $PWD/miniconda3/etc/profile.d/conda.sh
conda activate whisperenv

export HF_HOME=/juice6/scr6/nlp/child-child-comm/logs/hf_cache/

python diarize_whisper_models_1.py
