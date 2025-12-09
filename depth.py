# depth.py
import torch
import cv2
import numpy as np

class DepthEstimator:
    def __init__(self, model_type='MiDaS_small', device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = model_type
        # Load MiDaS via torch.hub
        # The intel-isl/MiDaS repo provides these models
        model = torch.hub.load('intel-isl/MiDaS', model_type)
        model.to(self.device)
        model.eval()
        self.model = model
        self.transform = torch.hub.load('intel-isl/MiDaS', 'transforms').small_transform if model_type == 'MiDaS_small' else torch.hub.load('intel-isl/MiDaS', 'transforms').default_transform
        # calibration_scale maps MiDaS relative depth -> meters; default requires an approximate scale
        self.calibration_scale = None

    def predict_depth_map(self, frame_bgr):
        """
        Input: BGR image (numpy)
        Output: depth_map (H x W) inverse-depth values from MiDaS
        """
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        input_tensor = self.transform(img).to(self.device)
        with torch.no_grad():
            prediction = self.model(input_tensor.unsqueeze(0))
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze().cpu().numpy()
        # prediction is relative inverse depth (higher means closer depending on variant). We'll invert it to a relative distance map
        depth_map = prediction
        # Normalize
        depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
        # Invert to get 'closer -> smaller' distances (not absolute)
        return depth_map

    def calibrate(self, frame, known_distance_m=2.0, bbox=None):
        """
        Calibrate conversion from relative depth to meters.
        You provide an object with known_distance_m in front of the camera; we compute scale.
        If bbox provided (x1,y1,x2,y2) use mean depth in bbox; else use center region.
        """
        depth_map = self.predict_depth_map(frame)
        h,w = depth_map.shape
        if bbox is not None:
            x1,y1,x2,y2 = bbox
            x1,x2 = max(0,int(x1)), min(w,int(x2))
            y1,y2 = max(0,int(y1)), min(h,int(y2))
            region = depth_map[y1:y2, x1:x2]
        else:
            cy, cx = h//2, w//2
            region = depth_map[cy-20:cy+20, cx-20:cx+20]
        mean_rel = float(region.mean())
        if mean_rel <= 0:
            mean_rel = float(depth_map.mean())
        # calibration scale: meters per (1 - rel_depth) or similar mapping
        # We'll store a simple linear mapping: distance_m = a / (rel + eps)  -> solve for a
        eps = 1e-6
        a = known_distance_m * (mean_rel + eps)
        self.calibration_scale = a
        return a

    def rel_to_meters(self, rel_depth):
        """
        Convert a rel_depth value (0..1 after our normalization) to meters using calibration_scale.
        We use distance = calibration_scale / (rel + eps)
        If not calibrated, we return a heuristic estimate: treat rel in [0,1] -> meters between 0.5 and 10m
        """
        if self.calibration_scale is None:
            # heuristic mapping: closer rel -> smaller meters
            # map rel 0->10m, 1->0.2m
            return float( (1.0 - rel_depth) * 9.8 + 0.2 )
        eps = 1e-6
        return float(self.calibration_scale / (rel_depth + eps))

    def bbox_distance(self, depth_map, bbox):
        """
        Compute distance (meters) for a bbox by sampling region's mean rel-depth and converting to meters.
        bbox: (x1, y1, x2, y2)
        """
        h,w = depth_map.shape
        x1,y1,x2,y2 = bbox
        x1,x2 = max(0,int(x1)), min(w,int(x2))
        y1,y2 = max(0,int(y1)), min(h,int(y2))
        region = depth_map[y1:y2, x1:x2]
        if region.size == 0:
            rel = float(depth_map.mean())
        else:
            rel = float(region.mean())
        meters = self.rel_to_meters(rel)
        return meters, rel
