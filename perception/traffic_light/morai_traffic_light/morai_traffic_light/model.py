"""YOLO model loading/inference in BGR image pixels, independent of ROS/UI."""
import hashlib
from pathlib import Path
import numpy as np
from .overlay import NAMES


class YoloTrafficModel:
    def __init__(self, weights, confidence=.35, image_size=640, device='0', max_detections=50):
        path = Path(weights).expanduser()
        if not path.is_file():
            raise ValueError('Specify a trained six-class weights file')
        if not 0 < confidence < 1 or image_size < 32 or max_detections < 1:
            raise ValueError('Invalid inference settings')
        from ultralytics import YOLO
        self.model = YOLO(str(path))
        if tuple(self.model.names[i] for i in range(len(self.model.names))) != NAMES:
            raise ValueError('Model class order does not match the six-class dataset')
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.options = dict(imgsz=image_size, conf=confidence, device=device,
                            verbose=False, max_det=max_detections)
        self.model.predict(np.zeros((image_size, image_size, 3), np.uint8), **self.options)

    def infer(self, frame):
        result = self.model.predict(frame, **self.options)[0]
        return [dict(class_id=int(row[5]), name=NAMES[int(row[5])],
                     confidence=float(row[4]), xyxy=[float(x) for x in row[:4]])
                for row in result.boxes.data.cpu().tolist()]
