# tts_stt.py
import threading
import queue
import pyttsx3
import time
import os

# VOSK STT
try:
    from vosk import Model, KaldiRecognizer
    import json
    import pyaudio
    VOSK_AVAILABLE = True
except Exception:
    VOSK_AVAILABLE = False

class TTS:
    def __init__(self, rate=150, voice=None):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', rate)
        if voice is not None:
            self.engine.setProperty('voice', voice)
        self.lock = threading.Lock()

    def speak(self, text, block=False):
        def _speak():
            with self.lock:
                self.engine.say(text)
                self.engine.runAndWait()
        t = threading.Thread(target=_speak, daemon=True)
        t.start()
        if block:
            t.join()

class STT:
    def __init__(self, vosk_model_path=None):
        self.queue = queue.Queue()
        self.running = False
        self.vosk_model_path = vosk_model_path or os.path.join('models', 'vosk-model-small-en-us-0.15')
        self.model = None
        if VOSK_AVAILABLE:
            if os.path.exists(self.vosk_model_path):
                self.model = Model(self.vosk_model_path)
            else:
                # model not present; user must download. We'll leave model None so fallback used.
                self.model = None

    def listen_once(self, timeout=8):
        """
        Return recognized text or None. If VOSK model not present, return None to indicate fallback required.
        """
        if not VOSK_AVAILABLE or self.model is None:
            return None
        rec = KaldiRecognizer(self.model, 16000)
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=8000)
        stream.start_stream()
        start = time.time()
        text = None
        while time.time() - start < timeout:
            data = stream.read(4000, exception_on_overflow=False)
            if rec.AcceptWaveform(data):
                r = rec.Result()
                j = json.loads(r)
                if 'text' in j:
                    text = j['text']
                    break
        stream.stop_stream()
        stream.close()
        p.terminate()
        return text

    def listen_background(self, callback, stop_event):
        """
        Run VOSK in background and call callback(text) when recognized.
        """
        if not VOSK_AVAILABLE or self.model is None:
            return
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=8000)
        stream.start_stream()
        rec = KaldiRecognizer(self.model, 16000)
        while not stop_event.is_set():
            data = stream.read(4000, exception_on_overflow=False)
            if rec.AcceptWaveform(data):
                r = rec.Result()
                try:
                    j = json.loads(r)
                    if 'text' in j and j['text'].strip():
                        callback(j['text'])
                except Exception:
                    pass
        stream.stop_stream()
        stream.close()
        p.terminate()
