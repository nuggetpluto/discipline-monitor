"""Чтение сохранённых событий и подготовка MP4 для браузера."""
import csv
from fractions import Fraction
from pathlib import Path
import tempfile

import av
import cv2


def read_log(directory):
    rows = []
    with (directory / "events.csv").open(encoding="utf-8-sig", newline="") as src:
        for record in csv.DictReader(src):
            for field in ("start", "end", "confidence"):
                record[field] = float(record[field])
            record["id"] = int(record["id"])
            for field in ("clip", "face"):
                if record[field]:
                    safe_file(directory, record[field])
            rows.append(record)
    return rows


def safe_file(directory, name):
    file = (directory / name).resolve()
    if not file.is_relative_to(directory.resolve()) or not file.is_file():
        raise ValueError("Файл отсутствует в папке сеанса")
    return file


def playback(path, cache):
    """Перекодируем mp4v в H.264. Оригиналы, журнал и метки времени не меняются."""
    meta = path.stat()
    dest = cache / f"{path.stem}_{meta.st_mtime_ns}_{meta.st_size}.mp4"
    if dest.exists():
        return dest
    cap = cv2.VideoCapture(str(path))
    try:
        fps = Fraction(cap.get(cv2.CAP_PROP_FPS)).limit_denominator(1001)
        if fps <= 0:
            raise ValueError("Не удалось определить частоту кадров.")
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            work = Path(tmp) / "preview.mp4"
            with av.open(str(work), mode="w", options={"movflags": "+faststart"}) as out:
                video = out.add_stream("libx264", rate=fps)
                video.width, video.height = int(cap.get(3)), int(cap.get(4))
                video.pix_fmt = "yuv420p"
                video.options = {"preset": "veryfast", "crf": "21"}
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    for packet in video.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")):
                        out.mux(packet)
                for packet in video.encode():
                    out.mux(packet)
            work.replace(dest)
        return dest
    finally:
        cap.release()
