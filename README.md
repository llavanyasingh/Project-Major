# Assistive Vision System for Visually Impaired Users

## Overview
Real-time object detection (YOLOv11 & YOLOv8), depth (MiDaS), voice feedback (pyttsx3), offline speech-to-text (VOSK), navigation hints, and evaluation metrics.

## Install
1. Create python venv:
python -m venv venv
venv\Scripts\activate # windows

2. Upgrade pip:
pip install -U pip

3. Install requirements:
pip install -r requirements.txt

4. If you want GPU acceleration, install a matching PyTorch build according to your CUDA version.

## Run
python main.py

## Notes
- Models (YOLOv8/YOLOv11 & MiDaS) are downloaded automatically the first time via ultralytics and torch.hub.
- To use live voice activation ensure microphone is available and VOSK is installed.