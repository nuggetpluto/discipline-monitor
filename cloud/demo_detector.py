"""Детектор для встроенного ролика. Экспорт YOLO26n с фиксированным входом 288 × 416."""

import ast
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class DemoDetector:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(Path(__file__).with_name("violations_detector.onnx")),
            sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0]
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])

    def detect(self, frame, confidence):
        # Сохраняем пропорции и добавляем поля, как при локальном вызове YOLO.
        h, w = frame.shape[:2]
        _, _, height, width = self.input.shape
        gain = min(width / w, height / h)
        nw, nh = round(w * gain), round(h * gain)
        left, top = (width - nw) // 2, (height - nh) // 2
        canvas = np.full((height, width, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
        tensor = cv2.dnn.blobFromImage(canvas, swapRB=True) / 255.0
        predictions = self.session.run(None, {self.input.name: tensor})[0][0].T
        # Первые четыре числа — центр и размер рамки. Затем идут оценки классов.
        labels = predictions[:, 4:].argmax(axis=1)
        scores = predictions[:, 4:].max(axis=1)
        mask = scores > confidence
        if not mask.any():
            return []
        boxes = predictions[mask, :4].copy()
        boxes[:, :2] -= boxes[:, 2:] / 2
        scores, labels = scores[mask], labels[mask]
        # В демо есть только еда. Перекрывающиеся рамки подавляем с тем же IoU, что в app.py.
        indices = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), labels.tolist(),
                                          float(confidence), 0.5)
        result = []
        for i in indices:
            if self.names[int(labels[i])] != "food":
                continue
            x, y, bw, bh = boxes[i]
            x0, x1 = np.clip(np.rint((np.array([x, x + bw]) - left) / gain), 0, w).astype(int)
            y0, y1 = np.clip(np.rint((np.array([y, y + bh]) - top) / gain), 0, h).astype(int)
            result.append(("food", float(scores[i]), (int(x0), int(y0), int(x1 - x0), int(y1 - y0))))
        return result
