"""Обработка камеры Streamlit и WebRTC. Один экземпляр на сеанс браузера."""
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import av
import cv2
from streamlit_webrtc import VideoProcessorBase

from .observations import CAMERA_PHONE_MIN, EyeDetector, LiveModel, LiveMonitor, RATE, fit_frame
from .pipeline import Monitor, report


class LiveProcessor(VideoProcessorBase):
    def __init__(self, model, settings, matcher, task, threshold, phone_threshold=CAMERA_PHONE_MIN,
                 face_confidence=.5):
        self.directory = TemporaryDirectory(prefix="discipline-webcam-")
        self.output = Path(self.directory.name)
        self.guard = RLock()
        self.closed = False
        self.last = None
        self.size = None
        self.start = None
        self.next_tick = 0.
        self.enroll_requested = False
        self.enrollment = ""
        self.measurement = None
        self.threshold = threshold
        self.eyes = EyeDetector(task, face_confidence) if task else None
        if self.eyes:
            model = LiveModel(model, self.eyes)
            model.camera = True
            model.eye_threshold = threshold
            model.phone_threshold = max(settings[0], phone_threshold)
            self.monitor = LiveMonitor(model, self.output, *settings, face_matcher=matcher)
        else:
            self.monitor = Monitor(model, self.output, *settings, face_matcher=matcher)

    def enroll(self):
        with self.guard:
            if not self.closed and self.monitor.face_matcher is not None:
                self.enroll_requested = True
                self.enrollment = "Смотрим следующий кадр…"

    def recv(self, frame):
        with self.guard:
            if self.closed:
                return frame
            now = time.monotonic()
            if self.start is None:
                self.start = now
            elapsed = now - self.start
            if elapsed >= self.next_tick or self.last is None:
                self.next_tick = (int(elapsed * RATE) + 1) / RATE
                self.accept_image(frame.to_ndarray(format="bgr24"), elapsed, RATE)
            return av.VideoFrame.from_ndarray(self.last, format="bgr24")

    def accept_image(self, image, elapsed, fps):
        """Единая обработка по времени захвата, независимо от задержки сети."""
        with self.guard:
            if self.closed:
                return
            image = fit_frame(image)
            # WebRTC может менять разрешение во время записи одного клипа.
            h, w = image.shape[:2]
            if self.size is None:
                self.size = (w, h)
            elif self.size != (w, h):
                width, height = self.size
                scale = min(width / w, height / h)
                nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
                dx, dy = width - nw, height - nh
                image = cv2.copyMakeBorder(cv2.resize(image, (nw, nh)),
                                           dy//2, dy-dy//2, dx//2, dx-dx//2, cv2.BORDER_CONSTANT)
            if self.enroll_requested:
                self.enroll_requested = False
                matcher = self.monitor.face_matcher
                item = matcher.extract(image)
                if item is not None:
                    matcher.enrolled["Участник-1"] = [item[1]]
                    self.enrollment = "Образец принят · Участник-1"
                else:
                    self.enrollment = "Нужно одно лицо в кадре. Повторите попытку."
            self.last = self.monitor.step(image, elapsed, fps)
            if self.eyes:
                self.measurement = self.monitor.model.measurement

    def finish(self, source=None):
        with self.guard:
            if self.closed:
                return
            self.closed = True
            try:
                note = source or "Веб-камера Streamlit. Видеофрагменты сохранены в segments/."
                if self.eyes and "phone_usage" in self.monitor.enabled:
                    note += f" Порог для телефона {self.monitor.model.phone_threshold:.2f}, минимум 2 с."
                if self.eyes and "closed_eyes" in self.monitor.enabled:
                    note += f" Порог для обоих глаз {self.threshold:.2f}, минимум 3 с подряд."
                    note += f" Максимум непрерывного закрытия по детектору — {self.monitor.longest_closed:.2f} с."
                report(self.monitor.finish(), self.output / "report.docx", source=note)
            finally:
                if self.eyes:
                    self.eyes.close()
                if self.monitor.face_matcher:
                    self.monitor.face_matcher.enrolled.clear()
                self.last = None
