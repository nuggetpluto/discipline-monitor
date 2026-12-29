"""Добровольные образцы текущего сеанса. В базе хранятся только векторы."""
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from .pipeline import FaceMatcher


def add_sample(samples, alias, data, models):
    alias = " ".join(alias.split())
    if (not 1 <= len(alias) <= 32 or not alias[0].isalnum()
            or any(not (c.isalnum() or c in " ._-") for c in alias)
            or alias.casefold() in {"неизвестный", "unknown", "участник-1"}):
        raise ValueError("Введите другой псевдоним. Начните с буквы или цифры.")
    if any(key.casefold() == alias.casefold() for key in samples):
        raise ValueError("Такое имя уже есть. Сначала удалите старый образец.")
    if len(samples) >= 20:
        raise ValueError("Для одного сеанса доступно до 20 участников.")
    if not data or len(data) > 5 * 1024**2:
        raise ValueError("Выберите фотографию JPG или PNG до 5 МБ.")
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as photo:
            if photo.width * photo.height > 16_000_000 or min(photo.size) < 40:
                raise ValueError("Нужно фото до 16 Мп со сторонами от 40 пикселей.")
            photo.thumbnail((960, 960))
            rgb = ImageOps.exif_transpose(photo).convert("RGB")
            frame = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError("Не удалось прочитать фото. Выберите JPG или PNG.") from error
    result = FaceMatcher(models).extract(frame)
    if result is None:
        raise ValueError("На фото должно быть одно хорошо видимое лицо.")
    samples[alias] = result[1].copy()


def build_matcher(models, directory, samples, register=False):
    if not (directory or samples or register):
        return None
    matcher = FaceMatcher(models, directory)
    for name, vector in samples.items():
        # Не объединяем случайно одинаковые имена в локальной базе и в браузере.
        label = name if name not in matcher.enrolled else f"{name} (сеанс)"
        matcher.enrolled[label] = [vector.copy()]
    return matcher
