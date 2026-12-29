"""Три сети YOLO26n для CPU с общей логикой для файла и веб-камеры."""
import ast
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort

from modules.pipeline import ClassroomModel


class Network:
    def __init__(self, filename):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(Path(__file__).parent / filename),
            sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])

    def predict(self, frame, conf, imgsz=416, verbose=False, rect=False):
        h, w = frame.shape[:2]
        _, _, height, width = self.input.shape
        gain = min(width / w, height / h)
        nw, nh = max(1, round(w * gain)), max(1, round(h * gain))
        left, top = (width - nw) // 2, (height - nh) // 2
        canvas = np.full((height, width, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
        tensor = cv2.dnn.blobFromImage(canvas, swapRB=True) / 255.0
        pred = self.session.run(None, {self.input.name: tensor})[0][0].T
        classes = pred[:, 4:4+len(self.names)]
        labels = classes.argmax(axis=1)
        scores = classes.max(axis=1)
        valid = scores > conf
        boxes, scores, labels = pred[valid, :4].copy(), scores[valid], labels[valid]
        boxes[:, :2] -= boxes[:, 2:] / 2
        keep = list(cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), labels.tolist(),
                                            float(conf), .5)) if len(scores) else []
        xyxy = boxes[keep].copy()
        xyxy[:, 2:] += xyxy[:, :2]
        xyxy = np.clip((xyxy - [left, top, left, top]) / gain, 0, [w, h, w, h])
        result = SimpleNamespace(names=self.names, boxes=SimpleNamespace(
            xyxy=xyxy, cls=labels[keep], conf=scores[keep]))
        if pred.shape[1] == 56:
            pts = pred[valid, 5:][keep].reshape(-1, 17, 3).copy()
            pts[:, :, :2] = (pts[:, :, :2] - [left, top]) / gain
            result.keypoints = SimpleNamespace(data=pts)
        return [result]


class DemoDetector(ClassroomModel):
    def __init__(self):
        self.objects = Network("violations_detector.onnx")
        self.items = Network("items.onnx")
        self.poses = Network("yolo26n-pose.onnx")
        self.lock = RLock()
