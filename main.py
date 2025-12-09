# main.py
import cv2
import numpy as np
import time
import threading
import signal
import sys
from models import Detector
from depth import DepthEstimator
from tts_stt import TTS, STT, VOSK_AVAILABLE
from utils import draw_bboxes, navigation_hint
from gui import SimpleGUI
from evaluate import compare_models

# Classes to detect for guidance (COCO subset)
COCO_CLASSES = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light',
                'fire hydrant','stop sign','bench','chair','sofa','potted plant','bed','dining table','toilet','tv']

class AssistiveVisionApp:
    def __init__(self, camera_id=0, imgsz=640):
        self.camera_id = camera_id
        self.cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW if sys.platform == 'win32' else 0)
        self.imgsz = imgsz
        # Load detectors
        print("Loading YOLOv11 model...")
        self.det_v11 = Detector('yolov11', imgsz=imgsz)
        print("Loading YOLOv8 model...")
        self.det_v8 = Detector('yolov8n', imgsz=imgsz)  # small yolov8 for speed
        self.active_detector = self.det_v11
        self.active_model_name = 'yolov11'
        # Depth
        print("Loading MiDaS depth model...")
        self.depth = DepthEstimator('MiDaS_small')
        # TTS/STT
        self.tts = TTS()
        self.stt = STT()
        # GUI
        self.gui = SimpleGUI()
        self.running = False
        self.stop_event = threading.Event()
        self.last_voice = ''
        self.fps = 0.0
        # Danger threshold
        self.warn_distance = 1.0  # meters
        # detection threshold already set in Detector
        # Start GUI loop thread
        self.gui_thread = threading.Thread(target=self.gui_loop, daemon=True)
        self.gui_thread.start()

    def toggle_model(self):
        if self.active_detector == self.det_v11:
            self.active_detector = self.det_v8
            self.active_model_name = 'yolov8'
        else:
            self.active_detector = self.det_v11
            self.active_model_name = 'yolov11'
        self.gui.set_model(self.active_model_name)

    def calibrate_depth(self, frame):
        # Ask user to place a known object at 2 meters, press enter etc. For simplicity we use center ROI.
        self.gui.set_status("Calibrating depth: place a known object ~2.0m in front and press Ask (Text) with 'calibrate 2'")
        self.tts.speak("Calibration: place a known object at two meters and press the calibrate button or say calibrate two meters.", block=False)

    def handle_query_text(self, text, last_frame, detections, depth_map):
        # Examples:
        # "Where is the chair?"
        # "Tell me about person"
        if not text:
            return "No query"
        self.last_voice = text
        self.gui.set_voice(text)
        tokens = text.lower().split()
        # find target class in tokens
        target = None
        for cls in COCO_CLASSES:
            if cls in text.lower():
                target = cls
                break
        if target is None:
            # ask user which object
            resp = f"I didn't find which object you asked. Please specify e.g., 'Where is the chair?'"
            self.tts.speak(resp)
            return resp
        # search detections for that class
        bboxes = []
        labels = []
        dists = []
        img_h, img_w = last_frame.shape[:2]
        for box, cls_idx, score in zip(detections.boxes.xyxy.cpu().numpy(), detections.boxes.cls.cpu().numpy(), detections.boxes.conf.cpu().numpy()):
            cls_idx = int(cls_idx)
            cls_name = self.active_detector.model.names[cls_idx] if hasattr(self.active_detector.model, 'names') else str(cls_idx)
            if cls_name == target:
                meters, rel = self.depth.bbox_distance(depth_map, box.astype(float))
                bboxes.append(box)
                labels.append(cls_name)
                dists.append(meters)
        if not bboxes:
            resp = f"No {target} found in view."
            self.tts.speak(resp)
            return resp
        # pick nearest
        i = int(np.argmin(dists))
        box = bboxes[i]
        cx = (box[0] + box[2]) / 2.0
        hint = navigation_hint(cx, img_w)
        meters = dists[i]
        direction_text = {"left":"slightly left", "right":"slightly right", "center":"center ahead"}[hint]
        resp = f"{target} at {meters:.1f} meters, {direction_text}. Move forward one step."
        # Optionally give turn instructions
        if hint == 'left':
            nav = "Turn slightly left and move forward."
        elif hint == 'right':
            nav = "Turn slightly right and move forward."
        else:
            nav = "Move forward."
        self.tts.speak(resp + " " + nav)
        return resp

    def process_frame(self, frame):
        """
        Returns annotated frame, detections_result, depth_map.
        """
        t0 = time.time()
        res = self.active_detector.predict(frame)
        t1 = time.time()
        depth_map = self.depth.predict_depth_map(frame)
        # Parse boxes
        boxes = []
        labels = []
        distances = []
        if hasattr(res, 'boxes') and len(res.boxes) > 0:
            for box in res.boxes:
                xyxy = box.xyxy.cpu().numpy().flatten()
                clsid = int(box.cls.cpu().numpy())
                cls_name = self.active_detector.model.names[clsid] if hasattr(self.active_detector.model, 'names') else str(clsid)
                meters, rel = self.depth.bbox_distance(depth_map, xyxy)
                boxes.append(xyxy)
                labels.append(cls_name)
                distances.append(meters)
                # warning
                if meters < self.warn_distance:
                    warn_text = f"Warning! {cls_name} at {meters:.2f} meters in front."
                    self.tts.speak(warn_text)
        annotated = draw_bboxes(frame, boxes, labels, distances)
        self.fps = 1.0 / max(1e-6, (time.time() - t0))
        return annotated, res, depth_map

    def run(self):
        self.running = True
        self.gui.set_model(self.active_model_name)
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.gui.set_status("Failed to read from camera")
                break
            frame = cv2.resize(frame, (self.imgsz, int(self.imgsz * frame.shape[0] / frame.shape[1])))
            annotated, res, depth_map = self.process_frame(frame)
            # Update GUI
            self.gui.update_frame(annotated)
            self.gui.set_fps(self.fps)
            # Check GUI events
            event, values = self.gui.read(timeout=1)
            if event == sg.WIN_CLOSED or event == 'Exit':
                self.stop()
                break
            elif event == '-STOP-':
                self.running = False
            elif event == '-TOGGLE-':
                self.toggle_model()
            elif event == '-CAL-':
                self.calibrate_depth(frame)
            elif event == '-ASK-':
                # attempt STT
                if VOSK_AVAILABLE:
                    self.gui.set_status("Listening (voice)...")
                    text = self.stt.listen_once(timeout=6)
                    if text:
                        resp = self.handle_query_text(text, frame, res, depth_map)
                        self.gui.set_status(resp)
                    else:
                        self.gui.set_status("No voice recognized. Try typing text.")
                else:
                    self.gui.set_status("VOSK not available. Type query.")
            elif event == '-ASKT-':
                text = values.get('-TEXT-','')
                resp = self.handle_query_text(text, frame, res, depth_map)
                self.gui.set_status(resp)
            elif event == '-EVAL-':
                # run comparison (may require dataset available), do in background
                self.gui.set_status("Running model comparison evaluation (may take a while)...")
                def eval_thread():
                    df = compare_models(self.det_v11, self.det_v8)
                    self.gui.set_status("Evaluation done. See console for results.")
                    print(df)
                t = threading.Thread(target=eval_thread, daemon=True)
                t.start()
            time.sleep(0.01)
        self.cap.release()
        self.gui.close()
        print("Exiting run loop.")

    def stop(self):
        self.running = False

if __name__ == '__main__':
    import PySimpleGUI as sg
    app = AssistiveVisionApp()
    try:
        app.run()
    except KeyboardInterrupt:
        app.stop()
