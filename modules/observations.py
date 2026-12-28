"""Проверка глаз и предметов на веб-камере по правилам работы 12."""
import cv2
import numpy as np

from .pipeline import ClassroomModel, KINDS, MIN_SECONDS, Monitor, overlap

EYE_THRESHOLD = 0.80
MAX_GAP = 0.45
RATE = 10
CAMERA_BOTTLE_MIN = .60
CAMERA_PHONE_MIN = .75
# Событие доступно при подключённом детекторе глаз.
KINDS["closed_eyes"] = "Глаза закрыты"
MIN_SECONDS["closed_eyes"] = 3.0


class EyeDetector:
    """Условие проверяется только на одном видимом лице."""
    def __init__(self, task, face_confidence=.5):
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
            min_face_detection_confidence=face_confidence,
            min_face_presence_confidence=face_confidence,
            num_faces=2, output_face_blendshapes=True)
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def read(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if len(result.face_blendshapes) != 1 or len(result.face_landmarks) != 1:
            return None
        scores = {v.category_name: v.score for v in result.face_blendshapes[0]}
        h, w = frame.shape[:2]
        points = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]])
        a, b = points.min(axis=0), points.max(axis=0)
        if min(b - a) < 70 or min(a) < 0 or b[0] >= w or b[1] >= h:
            return None
        lo = np.maximum(0, a - .3 * (b-a)).astype(int)
        hi = np.minimum([w, h], b + .3 * (b-a)).astype(int)
        return scores["eyeBlinkLeft"], scores["eyeBlinkRight"], tuple(map(int, (*lo, *(hi-lo))))

    def close(self):
        self.landmarker.close()


class LiveModel:
    def __init__(self, objects, eyes):
        self.objects, self.eyes = objects, eyes
        self.measurement = None
        self.eye_threshold = EYE_THRESHOLD
        self.phone_threshold = CAMERA_PHONE_MIN
        self.camera = False
        self.bottles = []
        self.timestamp = 0.

    def filter_phones(self, phones, objects):
        # Этикетка на бутылке иногда получает класс телефона. Сравниваем
        # рамки самих предметов до привязки телефона к человеку.
        now = self.timestamp
        self.bottles = [(t, box) for t, box in self.bottles if now - t <= 1.]
        for kind, score, box in objects:
            if kind == "bottle" and (score >= CAMERA_BOTTLE_MIN or
                                     any(overlap(box, old) >= .3 for _, old in self.bottles)):
                self.bottles.append((now, box))
        return [(score, box) for score, box in phones
                if score >= self.phone_threshold
                and not any(overlap(box, bottle) >= .3 for _, bottle in self.bottles)]

    def detect(self, frame, confidence):
        # В этом режиме одного наклона головы недостаточно для регистрации эпизода.
        options = {}
        if self.camera and isinstance(self.objects, ClassroomModel):
            options["phone_filter"] = self.filter_phones
        rows = [r for r in self.objects.detect(frame, confidence, **options) if r[0] != "sleeping"]
        self.measurement = self.eyes.read(frame)
        if self.measurement is not None:
            left, right, box = self.measurement
            if min(left, right) >= self.eye_threshold:
                rows.append(("closed_eyes", min(left, right), box))
        return rows


class LiveMonitor(Monitor):
    longest_closed = 0.
    strong_bottle = None

    def filter_bottles(self, detections, timestamp):
        # Один эпизод присутствия, даже если на бутылке несколько рамок.
        candidates = []
        for row in detections:
            if row[0] != "bottle":
                continue
            if row[1] >= CAMERA_BOTTLE_MIN:
                candidates.append(row)
            elif self.strong_bottle is not None:
                time_seen, box = self.strong_bottle
                if timestamp - time_seen <= .55 and overlap(box, row[2]) >= .3:
                    candidates.append(row)
        detections[:] = [row for row in detections if row[0] != "bottle"]
        if candidates:
            best = max(candidates, key=lambda row: row[1])
            if best[1] >= CAMERA_BOTTLE_MIN:
                self.strong_bottle = (timestamp, best[2])
            detections.append(best)

    def observe(self, detections, timestamp):
        if self.model.camera:
            self.filter_bottles(detections, timestamp)
            bottle = next((r[2] for r in detections if r[0] == "bottle"), None)
            for key, (kind, state) in list(self.pending.items()):
                if kind != "bottle":
                    continue
                gap = timestamp - state.last
                if state.event is None and gap > .55:
                    self.pending.pop(key)
                elif bottle is not None and gap <= self.buffer:
                    state.box = bottle
        # Разрыв непрерывности сбрасывает таймер даже при коротком открытии глаз.
        box = next((r[2] for r in detections if r[0] == "closed_eyes"), None)
        for key, (kind, state) in list(self.pending.items()):
            if kind != "closed_eyes":
                continue
            if box is None or timestamp - state.last > MAX_GAP or overlap(state.box, box) < .3:
                if state.event is None:
                    self.pending.pop(key)
                else:
                    # Закрытый эпизод дописывает буфер, но больше не связывается с новой рамкой.
                    state.box = (0, 0, 0, 0)
        super().observe(detections, timestamp)
        for kind, state in self.pending.values():
            if kind == "closed_eyes":
                self.longest_closed = max(self.longest_closed, state.last - state.start)

    def step(self, frame, timestamp, fps):
        self.model.timestamp = timestamp
        marked = super().step(frame, timestamp, fps)
        for kind, state in self.pending.values():
            if kind == "closed_eyes" and state.event and state.last == timestamp:
                self.collect_face_frame(state, frame, fps)
        return marked

    def close_track(self, track_id):
        kind, state = self.pending[track_id]
        super().close_track(track_id)
        if kind == "closed_eyes" and state.event and self.face_matcher and state.face_frames:
            name, crop = self.face_matcher.choose(state.face_frames)
            if crop is not None:
                photo = self.output / "faces" / f"event_{track_id:04d}.jpg"
                photo.parent.mkdir(exist_ok=True)
                if cv2.imwrite(str(photo), crop):
                    state.event.identity = name
                    state.event.face = str(photo.relative_to(self.output))

    def collect_face_frame(self, state, frame, fps):
        # Первый кадр сразу после подтверждения важен для коротких событий.
        if not state.face_frames or self.frame_index % max(1, round(fps / 2)) == 0:
            x, y, w, h = state.box
            crop = frame[max(0, y):max(0, y+h), max(0, x):max(0, x+w)]
            if crop.size and len(state.face_frames) < 12:
                state.face_frames.append(crop.copy())


def fit_frame(frame):
    h, w = frame.shape[:2]
    scale = min(1., 960/w, 640/h)
    size = tuple(int(dim*scale)//2*2 for dim in (w,h))
    return frame if size == (w,h) else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
