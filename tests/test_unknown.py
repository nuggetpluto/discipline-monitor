"""Проверки отказа от назначения имени. Для основных тестов фото не нужны."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
from docx import Document

from modules.enrollment import add_sample
from modules.pipeline import FaceMatcher, Monitor, report


UNKNOWN = "Неизвестный"
WORK12 = Path(__file__).resolve().parents[2] / "12"


class UnknownTest(unittest.TestCase):
    def setUp(self):
        self.matcher = FaceMatcher.__new__(FaceMatcher)
        self.matcher.enrolled = {}
        self.matcher.recognizer = Mock()
        self.matcher.recognizer.match.side_effect = lambda vec, score, method: score

    def test_threshold_and_nearest_neighbour(self):
        for scores, expected in [
            ({}, UNKNOWN),
            ({"А": [.49]}, UNKNOWN),
            ({"А": [.58], "Б": [.51]}, UNKNOWN),
            ({"А": [.91], "Б": [.91]}, UNKNOWN),
            ({"А": [.33, .77], "Б": [.48]}, "А"),
        ]:
            with self.subTest(scores=scores):
                self.matcher.enrolled = scores
                self.assertEqual(self.matcher.identify(None), expected)

    def test_reserved_names(self):
        for name in ("UNKNOWN", " unknown ", "Неизвестный"):
            with self.assertRaisesRegex(ValueError, "псевдоним"):
                add_sample({}, name, b"", None)

    def test_conflicts_and_unmatched_faces_count_for_objects_and_people(self):
        self.matcher.identify = lambda name: name
        self.matcher.extract = lambda item: item
        for labels, expected in [
            (["А", UNKNOWN, UNKNOWN], UNKNOWN),
            (["А", "А", UNKNOWN, UNKNOWN, UNKNOWN], UNKNOWN),
            (["А", "А", "А", "Б"], UNKNOWN),
            (["А", None, None], UNKNOWN),
            (["А", "А", UNKNOWN], "А"),
        ]:
            with self.subTest(labels=labels):
                frames = [(name, name, i) if name else None for i, name in enumerate(labels)]
                times = {i: i * .5 for i in range(len(labels))}
                for actual, crop in [self.matcher.choose(frames),
                                     self.matcher.choose_holder(enumerate(frames), times)]:
                    self.assertEqual(actual, expected)
                    if expected != UNKNOWN:
                        self.assertEqual(crop, expected)

    def test_unregistered_face_written_to_log_and_report(self):
        self.matcher.enrolled = {"А": [.29]}
        self.matcher.extract = lambda frame: (frame, None, 1)
        detector = Mock()
        detector.detect.return_value = [("phone_usage", .98, (4, 4, 90, 90))]
        frame = np.zeros((120, 160, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            monitor = Monitor(detector, folder, stride=1, face_matcher=self.matcher)
            for i in range(24):
                monitor.step(frame, i / 10, 10)
            rows = monitor.finish()
            self.assertEqual([r["identity"] for r in rows], [UNKNOWN])
            with (folder / "events.csv").open(encoding="utf-8-sig") as src:
                self.assertEqual(next(csv.DictReader(src))["identity"], UNKNOWN)
            report(rows, folder / "report.docx")
            table = Document(folder / "report.docx").tables[0]
            self.assertEqual(table.cell(1, 2).text, UNKNOWN)

    @unittest.skipUnless((WORK12 / "data/face_check/reference.png").is_file()
                         and (WORK12 / "data/face_check/other.jpg").is_file()
                         and (WORK12 / "models/sface.onnx").is_file()
                         and (WORK12 / "models/yunet.onnx").is_file(),
                         "Контрольные изображения и модели есть только в локальной работе 12")
    def test_local_photos_with_real_sface(self):
        matcher = FaceMatcher(WORK12 / "models")
        known, other = (cv2.imread(str(WORK12 / "data/face_check" / p))
                        for p in ("reference.png", "other.jpg"))
        self.assertIsNotNone(matcher.extract(other))
        matcher.enrolled["А"] = [matcher.extract(known)[1]]
        resized = cv2.resize(known, (480, 480))
        self.assertEqual(matcher.choose([resized])[0], "А")
        self.assertEqual(matcher.choose([other])[0], UNKNOWN)
        # Самый крупный снимок совпадает, но на остальных кадрах другое лицо.
        small = cv2.resize(other, (172, 172))
        self.assertIsNotNone(matcher.extract(small))
        self.assertEqual(matcher.choose([small, resized, small])[0], UNKNOWN)
        self.assertEqual(matcher.choose([resized, known])[0], "А")
        matcher.enrolled.clear()
        self.assertEqual(matcher.choose([resized])[0], UNKNOWN)
