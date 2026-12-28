"""Загрузка проверенных весов OpenCV Zoo и Google Face Landmarker."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import requests


BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
LANDMARKER = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
FILES = {
    "yunet.onnx": (
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "sface.onnx": (
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def download(folder, name, relative_url, checksum):
    target = folder / name
    if target.is_file():
        if sha256(target.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Контрольная сумма {name} отличается. Сохраните имеющийся файл в другом месте.")
        print(f"{name} уже на месте, SHA-256 совпадает.")
        return

    digest = sha256()
    with TemporaryDirectory(dir=folder) as staging:
        temp = Path(staging) / name
        url = LANDMARKER if relative_url == LANDMARKER else BASE + relative_url
        with requests.get(url, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            with temp.open("wb") as stream:
                for block in response.iter_content(256 * 1024):
                    digest.update(block)
                    stream.write(block)
        if digest.hexdigest() != checksum:
            raise ValueError(f"Контрольная сумма загруженного {name} не совпадает.")
        temp.replace(target)
    print(f"{name} загружен, SHA-256 совпадает.")


if __name__ == "__main__":
    destination = Path(os.getenv("DISCIPLINE_MODELS") or Path(__file__).resolve().parent).expanduser()
    destination.mkdir(exist_ok=True, parents=True)
    for filename, (url, expected) in FILES.items():
        download(destination, filename, url, expected)
