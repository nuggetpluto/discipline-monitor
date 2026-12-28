"""Доставка кадров через обычный сеанс Streamlit Cloud, без отдельной сети WebRTC."""
from base64 import b64decode, b64encode
from io import BytesIO
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from .pipeline import KINDS

FPS = 6
SIZE = (640, 360)
KEY = "browser_feed"
TEST_SOURCE = "Проверка канала на демонстрационном кадре с едой. Веб-камера не использовалась."


@st.cache_data(show_spinner=False)
def test_picture(path):
    reader = cv2.VideoCapture(str(path))
    try:
        reader.set(cv2.CAP_PROP_POS_MSEC, 1000)
        ok, image = reader.read()
        if not ok:
            return ""
        return b64encode(cv2.imencode(".jpg", image)[1]).decode("ascii")
    finally:
        reader.release()


def decode_image(text):
    if not isinstance(text, str) or len(text) > 400000:
        raise ValueError("Размер кадра")
    with Image.open(BytesIO(b64decode(text, validate=True)), formats=["JPEG"]) as pic:
        if pic.size != SIZE:
            raise ValueError("Разрешение кадра")
        return cv2.cvtColor(np.asarray(pic.convert("RGB")), cv2.COLOR_RGB2BGR)


class Transfer:
    """Один неподтверждённый пакет на сеанс. Повторы не создают событий."""
    def __init__(self):
        self.session = None
        self.seq = 0
        self.last_ms = -1
        self.test = False
        self.error = False

    def receive(self, packet, camera, factory):
        if not packet:
            return camera
        try:
            token, seq = packet["session"], packet["seq"]
            if not isinstance(token, str) or not 1 <= len(token) <= 64 or type(seq) is not int:
                raise ValueError("Заголовок")
            if token != self.session:
                if seq != 1:
                    return camera
                if camera and not camera.closed:
                    camera.finish(TEST_SOURCE if self.test else None)
                self.session, self.seq, self.last_ms = token, 0, -1
                self.test, self.error = bool(packet.get("test")), False
                camera = factory()
            if seq <= self.seq or self.error or not camera or camera.closed:
                return camera
            if seq != self.seq + 1:
                raise ValueError("Нарушена последовательность")
            frames = packet["frames"]
            if not isinstance(frames, list) or len(frames) > 8:
                raise ValueError("Размер пакета")
            for ms, text, enroll in frames:
                if type(ms) is not int or ms <= self.last_ms or not 0 <= ms <= 3600000:
                    raise ValueError("Время кадра")
                frame = decode_image(text)
                if enroll and not self.test:
                    camera.enroll()
                camera.accept_image(frame, ms / 1000, FPS)
                self.last_ms = ms
            self.seq = seq
            if packet.get("done"):
                camera.finish(TEST_SOURCE if self.test else None)
        except Exception:
            self.error = True
            logging.getLogger(__name__).exception("Обработка пакета камеры прервана")
            if camera and not camera.closed:
                camera.finish(TEST_SOURCE if self.test else None)
        return camera

    def render(self, camera, register, demo):
        boxes = []
        if camera and not camera.closed:
            for kind, score, box in camera.monitor.current:
                boxes.append([KINDS[kind], round(float(score), 2), *map(int, box)])
        data = dict(session=self.session, seq=self.seq, error=self.error, boxes=boxes,
                    count=camera.monitor.frame_index if camera else 0,
                    active=bool(camera and not camera.closed),
                    register=register, fps=FPS, sample=test_picture(demo) if not camera or camera.closed else "")
        capture(data=data, key=KEY, on_packet_change=lambda: None)


capture = st.components.v2.component(
    "classroom_capture",
    js=Path(__file__).with_name("capture.js").read_text(encoding="utf-8"),
    html="""
    <div id="preview" hidden>
      <video playsinline muted autoplay></video>
      <canvas width="640" height="360"></canvas>
    </div>
    <div class="controls">
      <button id="go">START</button>
      <button id="sample">Проверить без камеры</button>
      <button id="face" hidden>Запомнить лицо</button>
    </div>
    <div id="status" role="status"></div>
    """,
    css="""
    #preview {position:relative;background:#152529;border-radius:12px;overflow:hidden;aspect-ratio:16/9;margin-bottom:12px}
    video,canvas {position:absolute;width:100%;height:100%;object-fit:contain;inset:0}
    .controls {display:flex;align-items:center;gap:10px;flex-wrap:wrap}
    button {font:inherit;border:1px solid #9aacae;border-radius:8px;color:inherit;
            padding:9px 16px;cursor:pointer;background:transparent}
    button:hover {border-color:#127368}
    #go {background:#127368;color:white;border:1px solid transparent;min-width:100px}
    #go.stop {background:#b23838}
    #status {font-size:14px;line-height:1.55;margin-top:8px}
    button:disabled {opacity:.55;cursor:default}
    """
)
