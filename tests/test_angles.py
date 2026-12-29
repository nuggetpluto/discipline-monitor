"""Геометрия предметов, ложные жесты и пороги времени. Камера не нужна."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from modules.items import Pose
from modules.observations import LiveModel, LiveMonitor
from modules.pipeline import ClassroomModel, default_detector, holder_heads


PERSON = (5, 0, 170, 200)
EAR = (68, 42, 16, 26)
PHOTO_DIR = Path(__file__).resolve().parents[2] / "12/data/context/images/test"


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.model = ClassroomModel.__new__(ClassroomModel)
        self.pose = Pose(PERSON, [], (90, 50, .98), [(75, 55)], 30)

    def test_phone_at_ear_hidden_wrist(self):
        self.assertEqual(self.model.handheld_phones(None, [(.7, EAR)], [self.pose]),
                         [("phone_usage", .7, PERSON)])

    def test_no_phone_no_contact_or_ambiguous(self):
        self.pose.wrists = [(75, 55)]
        self.assertEqual(self.model.handheld_phones(None, [], [self.pose]), [])
        self.assertEqual(self.model.handheld_phones(None, [(.98, (10, 140, 18, 30))], [self.pose]), [])
        other = Pose((20,0,180,210), [], (95,50,.92), [(83, 55)], 31)
        self.assertEqual(self.model.handheld_phones(None, [(.92, EAR)], [self.pose, other]), [])

    def test_food_on_table_or_in_hand(self):
        people = [(PERSON, [(88, 132)], (88, 36, .99))]
        self.assertFalse(holder_heads((8, 110, 150, 45), people, "food"))
        self.assertFalse(holder_heads((67, 133, 34, 45), people, "food"))
        self.assertTrue(holder_heads((67, 103, 34, 45), people, "food"))

    def test_rotated_bottle_requires_current_support(self):
        with tempfile.TemporaryDirectory() as output:
            live = LiveModel(None, None)
            monitor = LiveMonitor(live, output)
            b = (55, 55, 51, 37)
            rows = [("bottle", .51, b)]
            live.close_bottles.add(b)
            monitor.filter_bottles(rows, 0.)
            self.assertEqual(len(rows), 1)
            live.close_bottles.clear()
            monitor.filter_bottles(rows, .8)
            self.assertFalse(rows)

    def test_camera_without_eye_model_still_checks_phone(self):
        objects = Mock(spec=ClassroomModel)
        objects.detect.return_value = []
        model = LiveModel(objects, None)
        model.camera = True
        model.detect(np.zeros((120, 160, 3), np.uint8), .35)
        self.assertEqual(objects.detect.call_args.kwargs["phone_filter"], model.filter_phones)


@unittest.skipUnless(PHOTO_DIR.is_dir(), "Дополнительные фотографии COCO хранятся локально")
class LocalFrames(unittest.TestCase):
    def test_targets_and_log(self):
        model = default_detector(Path(__file__).resolve().parents[1] / "models")
        for stem, label in [("205636", "bottle"), ("475043", "bottle"), ("375621", "food")]:
            with self.subTest(stem=stem), tempfile.TemporaryDirectory() as output:
                frame = cv2.imread(str(PHOTO_DIR / f"000000{stem}.jpg"))
                live = LiveModel(model, None)
                live.camera = True
                mon = LiveMonitor(live, output, stride=1, enabled=[label])
                # Один и тот же кадр проверяет таймер, а не движение человека.
                for i in range(11):
                    mon.step(frame, i/6, 6)
                    if i < 9:
                        self.assertFalse(any(s.event for _, s in mon.pending.values()))
                events = mon.finish()
                self.assertEqual([e["kind"] for e in events], [label])
                self.assertEqual(events[0]["identity"], "Неизвестный")
                self.assertTrue((Path(output)/events[0]["clip"]).is_file())


if __name__ == "__main__":
    unittest.main()
