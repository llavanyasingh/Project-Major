# models.py
import time
import numpy as np
from ultralytics import YOLO
import torch

class Detector:
    def __init__(self, model_name='yolov11', device=None, imgsz=640, conf=0.25, iou=0.45):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        # Load model via ultralytics. First time will download weights.
        self.model = YOLO(model_name)  # model_name like 'yolov11' or 'yolov8n.pt' or 'yolov8n'
        self.model.fuse()
        # set parameters
        self.model.params = {'imgsz': imgsz, 'conf': conf, 'iou': iou, 'device': self.device}

    def predict(self, frame, augment=False):
        """
        Run inference on a single frame (numpy BGR). Returns results list similar to ultralytics.
        """
        img = frame[..., ::-1]  # BGR -> RGB
        results = self.model.predict(source=img, stream=False, save=False, conf=self.conf, iou=self.iou, augment=augment, verbose=False)
        # results is a list; take first
        if isinstance(results, list):
            res = results[0]
        else:
            res = results
        # res.boxes: xyxy, scores, cls
        return res

    def fps_benchmark(self, frame, n=50):
        # Run warmup
        for _ in range(5):
            _ = self.predict(frame)
        t0 = time.time()
        for _ in range(n):
            _ = self.predict(frame)
        t1 = time.time()
        fps = n / (t1 - t0)
        return fps

    def eval_on_dataset(self, data_config='coco128.yaml', batch=16):
        """
        Use ultralytics' model.val to compute mAP/precision/recall. The user must have the dataset specified by data_config.
        Returns the dictionary of metrics returned by ultralytics.
        """
        metrics = self.model.val(data=data_config, batch=batch, imgsz=self.imgsz, verbose=False)
        return metrics
