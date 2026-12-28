import csv
import math
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

KINDS = {
    "sleeping": "Поза сна",
    "phone_usage": "Телефон в руках",
    "bottle": "Бутылка",
    "food": "Еда",
}
MIN_SECONDS = {"sleeping": 3.0, "phone_usage": 2.0, "bottle": 1.5, "food": 1.5}


HAND_OBJECTS = {"bottle", "food"}


@dataclass
class Event:
    id: int
    kind: str
    start: float
    end: float
    confidence: float
    clip: str
    identity: str = "Неизвестный"
    face: str = ""


@dataclass
class Pending:
    start: float
    last: float
    confidence: float
    box: tuple
    event: Event | None = None
    writer: object = None
    # Номера исходных кадров и области участника, без копий изображений.
    face_boxes: dict = field(default_factory=dict)
    clip_start: int = 0
    ambiguous: bool = False
    contact_times: dict = field(default_factory=dict)


def segment_faces(path, boxes, clip_start, stride, *, exact=False):
    """Читаем закрытый MP4. Не ищем посторонние лица в хвосте записи."""
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened():
            raise OSError("Не удалось открыть сохранённый фрагмент для анализа лиц")
        index = clip_start
        last = max(boxes)
        # На камере с низким FPS нужен хотя бы один образец в секунду.
        step = max(1, min(10, round(reader.get(cv2.CAP_PROP_FPS))))
        while index <= last and reader.grab():
            # Для предмета берём только кадры с подтверждённой связью с кистью.
            sample = index in boxes if exact else (index - clip_start) % step == 0
            if sample:
                # На пропущенном кадре действует последняя рамка текущего шага YOLO.
                box = next((boxes[j] for j in range(index, index-stride, -1) if j in boxes), None)
                if box is not None:
                    ok, frame = reader.retrieve()
                    if ok:
                        x, y, w, h = box
                        patch = frame[max(0, y):max(0, y+h), max(0, x):max(0, x+w)]
                        if patch.size:
                            yield (index, patch) if exact else patch
            index += 1
    finally:
        reader.release()


class ClassroomModel:
    def __init__(self, objects, poses=None):
        from ultralytics import YOLO

        self.objects = YOLO(objects)
        self.poses = YOLO(poses) if poses is not None else None
        self.lock = RLock()

    def detect(self, frame, confidence, *, phone_filter=None):
        with self.lock:
            result = self.objects.predict(frame, conf=confidence, imgsz=416, verbose=False)[0]
            detections = []
            phones = []
            for xyxy, label, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
                x, y, right, bottom = map(round, xyxy)
                kind = result.names[int(label)]
                box = (x, y, right - x, bottom - y)
                if kind == "cell phone":
                    phones.append((score, box))
                elif kind in KINDS:
                    detections.append((kind, score, box))
            if phone_filter is not None:
                phones = phone_filter(phones, detections)
            if phones and self.poses is not None:
                detections.extend(self.handheld_phones(frame, phones))
            return detections

    def people(self, frame):
        pose = self.poses.predict(frame, conf=.25, imgsz=416, verbose=False)[0]
        if not len(pose.boxes.xyxy):
            return []
        candidates = []
        for xyxy, points in zip(pose.boxes.xyxy.tolist(), pose.keypoints.data.tolist()):
            x0, y0, x1, y1 = map(round, xyxy)
            wrists = [(x, y) for x, y, score in points[9:11] if score >= .35]
            candidates.append(((x0, y0, x1-x0, y1-y0), wrists, points[0]))
        return candidates

    def handheld_phones(self, frame, phones):
        candidates = self.people(frame)
        # Несколько рамок телефона у одной позы дают одно наблюдение.
        handheld = {}
        for score, (x, y, w, h) in phones:
            center = (x + w / 2, y + h / 2)
            matches = [person for person, wrists, _ in candidates
                       if any(math.dist(center, wrist) <= max(12, person[2] * .17, max(w, h) * .65) for wrist in wrists)]
            if len(matches) == 1:
                person = matches[0]
                handheld[person] = max(score, handheld.get(person, 0.))
        return [("phone_usage", score, person) for person, score in handheld.items()]


def holder_heads(box, people):
    """Расстояние от запястья до края предмета, в масштабе позы человека."""
    x, y, w, h = box
    heads = []
    for (px, py, pw, ph), wrists, (nx, ny, score) in people:
        # У крупного плана запястье может оказаться ниже дна высокой бутылки.
        reach = max(6, min(max(.16 * pw, .08 * ph), .23 * ph))
        if not any(math.hypot(max(x-wx, 0, wx-x-w), max(y-wy, 0, wy-y-h)) <= reach
                   for wx, wy in wrists):
            continue
        # Даже человек с невидимым лицом участвует в проверке неоднозначности.
        head = None
        if score >= .5 and px <= nx <= px+pw and py <= ny <= py+ph:
            radius = round(min(.55 * pw, .55 * ph, max(.21 * ph, 1.3 * (ny-py))))
            head = (round(nx)-radius, round(ny)-radius, 2*radius, 2*radius)
        heads.append(head)
    return heads


def overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    common = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return common / max(aw * ah + bw * bh - common, 1)


class Monitor:
    def __init__(self, model, output, confidence=0.35, buffer=3.0, stride=2, enabled=None, face_matcher=None):
        self.model = model
        self.output = Path(output)
        (self.output / "segments").mkdir(parents=True, exist_ok=True)
        self.confidence = float(confidence)
        self.buffer = float(buffer)
        self.stride = int(stride)
        self.enabled = set(KINDS if enabled is None else enabled)
        if self.stride < 1 or self.buffer < 0.55:
            raise ValueError("Пропуск кадров должен быть положительным, буфер не короче 0,55 с")
        self.face_matcher = face_matcher
        detector = model if isinstance(model, ClassroomModel) else getattr(model, "objects", None)
        self.pose_model = detector if isinstance(detector, ClassroomModel) and detector.poses is not None else None
        self.last_pose_time = -math.inf
        self.events = []
        self.pending = {}
        self.frame_index = 0
        self.next_track = 1
        self.current = []
        self.recent = deque()
        self.lock = RLock()

    def close_track(self, track_id):
        kind, state = self.pending.pop(track_id)
        if state.event is None:
            return
        state.writer.release()
        state.event.end = round(state.last, 3)
        state.event.confidence = round(state.confidence, 4)
        if self.face_matcher and state.face_boxes and not state.ambiguous:
            held = kind in HAND_OBJECTS
            boxes = state.face_boxes
            if held and len(boxes) > 16:
                # На длинных записях равномерно распределяем проверки по эпизоду.
                keys = list(boxes)
                boxes = {keys[i]: boxes[keys[i]] for i in np.linspace(0, len(keys)-1, 16, dtype=int)}
            samples = segment_faces(self.output / state.event.clip, boxes,
                                    state.clip_start, self.stride, exact=held)
            if held:
                identity, crop = self.face_matcher.choose_holder(samples, state.contact_times)
            else:
                identity, crop = self.face_matcher.choose(samples)
            if crop is not None:
                path = self.output / "faces" / f"event_{state.event.id:04d}.jpg"
                path.parent.mkdir(exist_ok=True)
                if cv2.imwrite(str(path), crop):
                    state.event.face = str(path.relative_to(self.output))
            state.event.identity = identity
        self.events.append(state.event)

    def record_holders(self, frame, timestamp):
        if not (self.pose_model and self.face_matcher and self.face_matcher.enrolled):
            return
        objects = [s for kind, s in self.pending.values()
                   if kind in HAND_OBJECTS and s.last == timestamp and not s.ambiguous]
        if not objects or timestamp - self.last_pose_time < .15:
            return
        self.last_pose_time = timestamp
        # Одна оценка поз на исходном кадре для всех бутылок и еды.
        with self.pose_model.lock:
            people = self.pose_model.people(frame)
        for state in objects:
            heads = holder_heads(state.box, people)
            if len(heads) > 1:
                state.ambiguous = True
            elif heads and heads[0] is not None:
                state.face_boxes[self.frame_index] = heads[0]
                state.contact_times[self.frame_index] = timestamp

    def step(self, frame, timestamp, fps):
        with self.lock:
            if self.frame_index % self.stride == 0:
                self.current = [row for row in self.model.detect(frame, self.confidence) if row[0] in self.enabled]
                self.observe(self.current, timestamp)
                self.record_holders(frame, timestamp)
            annotated = frame.copy()
            for kind, confidence, (x, y, w, h) in self.current:
                cv2.rectangle(annotated, (x, y), (x+w, y+h), (90, 213, 255), 2)
                cv2.putText(annotated, f"{kind} {confidence:.2f}", (x, max(y-6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 213, 255), 1, cv2.LINE_AA)
            while self.recent and timestamp - self.recent[0][0] > max(MIN_SECONDS.values()) + 0.6:
                self.recent.popleft()
            for track_id, (kind, state) in list(self.pending.items()):
                age = timestamp - state.last
                if (self.face_matcher and kind in {"phone_usage", "sleeping", "closed_eyes"}
                        and state.last == timestamp and self.frame_index % self.stride == 0):
                    state.face_boxes[self.frame_index] = state.box
                # Время ожидания следующей рамки не входит в длительность события.
                if state.event is None and state.last - state.start + 1e-9 >= MIN_SECONDS[kind] and age <= 0.55:
                    ident = track_id
                    clip = self.output / "segments" / f"event_{ident:04d}.mp4"
                    h, w = annotated.shape[:2]
                    state.writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not state.writer.isOpened():
                        state.writer.release()
                        raise OSError("Не удалось открыть запись видеофрагмента")
                    state.event = Event(ident, kind, round(state.start, 3), round(state.last, 3),
                                        state.confidence, str(clip.relative_to(self.output)))
                    state.clip_start = self.frame_index
                    for marked_time, marked_frame in self.recent:
                        if marked_time >= state.start:
                            state.writer.write(marked_frame)
                            state.clip_start -= 1
                if state.event is None and age > 0.55 or state.event is not None and age > self.buffer:
                    self.close_track(track_id)
                elif state.event is not None:
                    state.writer.write(annotated)
            self.recent.append((timestamp, annotated))
            self.frame_index += 1
            return annotated

    def observe(self, detections, timestamp):
        unassigned = set(self.pending)
        for kind, confidence, box in sorted(detections, key=lambda row: -row[1]):
            candidates = [(overlap(box, self.pending[track][1].box), track) for track in unassigned
                          if kind == self.pending[track][0]
                          and (kind != "phone_usage" or timestamp - self.pending[track][1].last <= .55)]
            iou, track = max(candidates, default=(0, None))
            if iou >= 0.3:
                unassigned.remove(track)
                state = self.pending[track][1]
                state.last = timestamp
                state.confidence = max(confidence, state.confidence)
                state.box = box
            else:
                self.pending[self.next_track] = (kind, Pending(timestamp, timestamp, confidence, box))
                self.next_track += 1

    def snapshot(self):
        with self.lock:
            return sorted((asdict(event) for event in self.events), key=lambda row: row["start"])

    def finish(self):
        with self.lock:
            for track in list(self.pending):
                self.close_track(track)
            rows = self.snapshot()
            with (self.output / "events.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(Event.__dataclass_fields__))
                writer.writeheader()
                writer.writerows(rows)
            return rows


class FaceMatcher:
    def __init__(self, models, enrollment=None):
        models = Path(models)
        self.detector = cv2.FaceDetectorYN.create(str(models / "yunet.onnx"), "", (320, 320), score_threshold=.85)
        self.recognizer = cv2.FaceRecognizerSF.create(str(models / "sface.onnx"), "")
        self.enrolled = {}
        if enrollment is None:
            return
        for person in sorted(Path(enrollment).glob("*")):
            if not person.is_dir():
                continue
            for photo in sorted(person.glob("*")):
                frame = cv2.imread(str(photo))
                extracted = self.extract(frame) if frame is not None else None
                if extracted is not None:
                    self.enrolled.setdefault(person.name, []).append(extracted[1])

    def candidate(self, frame):
        h, w = frame.shape[:2]
        if min(h, w) < 40:
            return None
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        if faces is None or len(faces) != 1:
            return None
        face = faces[0]
        aligned = self.recognizer.alignCrop(frame, face)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        quality = float(face[2] * face[3]) * (1 + min(sharpness / 200., 1.))
        return aligned, quality

    def extract(self, frame):
        found = self.candidate(frame)
        if found is None:
            return None
        aligned, quality = found
        return aligned, self.recognizer.feature(aligned).copy(), quality

    def choose(self, frames):
        best = max((item for frame in frames if (item := self.candidate(frame)) is not None),
                   key=lambda row: row[1], default=None)
        if best is None:
            return "Неизвестный", None
        crop, _ = best
        embedding = self.recognizer.feature(crop).copy()
        return self.identify(embedding), crop

    def identify(self, embedding):
        ranking = sorted(((max(self.recognizer.match(embedding, known, cv2.FaceRecognizerSF_FR_COSINE)
                               for known in embeddings), identity) for identity, embeddings in self.enrolled.items()),
                         reverse=True)
        known = ranking and ranking[0][0] >= .45 and (len(ranking) == 1 or ranking[0][0] - ranking[1][0] >= .08)
        return ranking[0][1] if known else "Неизвестный"

    def choose_holder(self, samples, times):
        """Одно имя на нескольких кадрах контакта, без конкурирующих совпадений."""
        unknown = "Неизвестный", None
        if len(times) < 2:
            return unknown
        matches = {}
        for index, frame in samples:
            item = self.extract(frame)
            if item is None:
                continue
            crop, embedding, quality = item
            name = self.identify(embedding)
            if name != "Неизвестный":
                matches.setdefault(name, []).append((times[index], quality, crop))
        if len(matches) != 1:
            return unknown
        name, hits = next(iter(matches.items()))
        if hits[-1][0] - hits[0][0] + 1e-9 < .3:
            return unknown
        return name, max(hits, key=lambda hit: hit[1])[2]


def report(rows, output, source=None):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    output = Path(output)
    document = Document()
    for style in ("Title", "Normal"):
        document.styles[style].font.name = "Calibri"
        document.styles[style].font.color.rgb = RGBColor(0, 0, 0)
    document.styles["Title"].font.size = Pt(25)
    for border in document.styles["Title"].element.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    document.add_paragraph("Журнал событий в аудитории", style="Title")
    document.add_paragraph(f"Количество событий для просмотра — {len(rows)}. "
                           "Интервалы отсчитаны от начала видеозаписи.")
    if source:
        document.add_paragraph(source)
    counts = Counter(KINDS[row["kind"]] for row in rows)
    if counts:
        document.add_paragraph(", ".join(f"{kind} — {count}" for kind, count in counts.items()) + ".")
    table = document.add_table(rows=1, cols=5)
    table.style = "Light Shading Accent 1"
    table.autofit = False
    widths = [Inches(x) for x in (0.95, 1.30, 1.15, 1.25, 1.35)]
    for column, width in zip(table.columns, widths):
        column.width = width
    for cell, width in zip(table.rows[0].cells, widths):
        cell.width = width
    for cell, title in zip(table.rows[0].cells, ["Время, с", "Событие", "Имя", "Уверенность", "Клип"]):
        cell.text = title
    for row in rows:
        values = (f'{row["start"]:.1f}–{row["end"]:.1f}', KINDS[row["kind"]],
                  row["identity"], f'{row["confidence"]:.0%}', row["clip"])
        for cell, value, width in zip(table.add_row().cells, values, widths):
            cell.text = value
            cell.width = width
        path = output.parent / row["face"]
        if row["face"] and path.is_file():
            document.add_paragraph(f'Фото события {row["id"]} — {row["face"]}')
            document.add_picture(str(path), width=Inches(0.75))
    document.add_paragraph("Для решения по событию требуется просмотр видеозаписи. "
                           "Рамка телефона или еды не определяет намерения человека.")
    document.save(output)


def open_source(source):
    return cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))


def run(source, model, output, confidence=.35, buffer=3., stride=2, enabled=None, face_matcher=None,
        on_frame=None, stop=None):
    capture = open_source(source)
    if not capture.isOpened():
        capture.release()
        raise OSError("Источник видео не открылся")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and fps > 0 else 24.
    monitor = Monitor(model, output, confidence, buffer, stride, enabled, face_matcher)
    started = time.monotonic()
    live = str(source).isdigit() or str(source).startswith(("rtsp:", "rtmp:"))
    try:
        while stop is None or not stop.is_set():
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = time.monotonic() - started if live else monitor.frame_index / fps
            annotated = monitor.step(frame, timestamp, fps)
            if on_frame is not None:
                on_frame(annotated, monitor.snapshot())
        if monitor.frame_index == 0 and (stop is None or not stop.is_set()):
            raise OSError("Источник открылся, но не передал кадров. Проверьте формат и подключение.")
    finally:
        capture.release()
        rows = monitor.finish()
    return rows
