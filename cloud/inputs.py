"""Ограниченный ввод для общего сервера. Никаких путей или потоков из локальной сети."""
from fractions import Fraction
from pathlib import Path
import time
from urllib.parse import urlsplit

import av
import cv2
import requests

MAX_BYTES = 50 * 1024 * 1024
EXAMPLE = "https://raw.githubusercontent.com/nuggetpluto/discipline-monitor/main/demo/food.mp4"
FORMATS = {"mp4": "mov", "mov": "mov", "avi": "avi", "mkv": "matroska"}
HOSTS = {"raw.githubusercontent.com", "storage.googleapis.com"}


def supported(url):
    try:
        parts = urlsplit(url)
        return (parts.scheme == "https" and parts.netloc in HOSTS
                and parts.path.lower().endswith(tuple("." + ext for ext in FORMATS)) and not parts.fragment
                and not parts.query and not any(c.isspace() for c in url))
    except ValueError:
        return False


def fetch(url, target):
    if not supported(url):
        raise ValueError("Нужна прямая ссылка HTTPS на MP4, MOV, AVI или MKV с разрешённого сайта.")
    deadline = time.monotonic() + 40
    with requests.get(url, timeout=(6, 12), stream=True, allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError("Не удалось скачать видео. Проверьте ссылку или загрузите файл.")
        with target.open("wb") as stream:
            for chunk in response.iter_content(128 * 1024):
                if stream.tell() + len(chunk) > MAX_BYTES or time.monotonic() > deadline:
                    raise ValueError("Загрузка прервана. Нужен короткий ролик до 50 МБ.")
                stream.write(chunk)


def prepare(source, directory, stop):
    # Только перечисленные контейнеры, без автоматического выбора сетевого протокола.
    ext = Path(urlsplit(source).path if isinstance(source, str) else source).suffix.lower()
    container = FORMATS.get(ext[1:])
    if not container:
        raise ValueError("Неподдерживаемое расширение видео.")
    incoming = directory / ("input" + ext)
    if isinstance(source, str):
        fetch(source, incoming)
    elif source != incoming:
        raise ValueError("Неизвестный источник")
    target = directory / "video.mp4"
    writer = None
    count = 0
    start = time.monotonic()
    try:
        with incoming.open("rb") as stream, av.open(stream, format=container, options={
                "enable_drefs": "0", "use_absolute_path": "0", "protocol_whitelist": "pipe"}) as video:
            track = video.streams.video[0]
            if not (0 < track.width <= 3840 and 0 < track.height <= 3840 and
                    track.width * track.height <= 3840*2160):
                raise ValueError("Разрешение видео больше 4K.")
            fps = min(float(track.average_rate or Fraction(25)), 30.)
            if fps < 1:
                raise ValueError("Неподдерживаемая частота кадров.")
            first = None
            for i, frame in enumerate(video.decode(track)):
                if stop.is_set() or time.monotonic() - start > 60 or i >= 7200:
                    break
                t = frame.time if frame.time is not None else i / fps
                if first is None:
                    first = t
                if t - first >= 60 or count >= 600:
                    break
                if t - first + .0001 < count / 10:
                    continue
                if writer is None:
                    ratio = min(960 / frame.width, 720 / frame.height, 1.)
                    w, h = (max(2, int(d * ratio) // 2 * 2) for d in (frame.width, frame.height))
                    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 10., (w, h))
                    if not writer.isOpened():
                        raise OSError("Не удалось подготовить запись.")
                image = frame.reformat(width=w, height=h, format="bgr24").to_ndarray()
                while count <= round((t-first)*10) and count < 600:
                    writer.write(image)
                    count += 1
    finally:
        if writer is not None:
            writer.release()
        incoming.unlink(missing_ok=True)
    if not count:
        raise ValueError("Нет читаемых кадров.")
    return target
