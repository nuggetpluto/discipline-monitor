"""Локальные проверки без персональных данных и доступа к камере."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import av
import numpy as np

from modules.camera import LiveProcessor
from modules.observations import LiveModel
from modules.pipeline import ClassroomModel, Monitor
from modules.review import playback, read_log, safe_file


class Objects:
    def detect(self, frame, confidence):
        return [("sleeping", .98, (0, 0, 100, 100)), ("bottle", .53, (20, 10, 30, 60))]


class CameraTest(unittest.TestCase):
    def test_phone_threshold_only_for_camera(self):
        model = LiveModel(None, None)
        box = (10, 5, 40, 100)
        self.assertEqual(model.filter_phones([(.59, box)], []), [])
        self.assertEqual(model.filter_phones([(.60, box)], []), [(.60, box)])
        model.phone_threshold = .75
        self.assertEqual(model.filter_phones([(.69, box)], []), [])
        self.assertEqual(model.filter_phones([(.75, box)], []), [(.75, box)])
        model.phone_threshold = .60
        self.assertEqual(model.filter_phones([(.69, box)], []), [(.69, box)])

    def test_phone_boxes_per_person(self):
        model = ClassroomModel.__new__(ClassroomModel)
        model.poses = Mock()
        pose = model.poses.predict.return_value = [Mock()]
        pose[0].boxes.xyxy = np.array([[0, 0, 70, 120], [80, 0, 150, 120]])
        points = np.zeros((2, 17, 3))
        points[:, 9] = [(25, 30, .9), (105, 30, .9)]
        pose[0].keypoints.data = points
        phones = [(.7, (18, 19, 14, 22)), (.92, (20, 20, 10, 20)),
                  (.8, (16, 20, 14, 19)), (.75, (100, 20, 10, 20))]
        self.assertEqual(model.handheld_phones(None, phones),
                         [("phone_usage", .92, (0, 0, 70, 120)),
                          ("phone_usage", .75, (80, 0, 70, 120))])

    def test_pause_cannot_confirm_short_phone_event(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Mock()
            monitor = Monitor(model, folder, stride=1)
            frame = np.zeros((120, 160, 3), np.uint8)
            for t in [i / 10 for i in range(19)] + [1.81, 2.1, 2.6]:
                model.detect.return_value = [("phone_usage", .94, (0, 0, 70, 120))] if t <= 1.81 else []
                monitor.step(frame, t, 10)
            self.assertEqual(monitor.finish(), [])

    def test_bottle_label_and_separate_phone(self):
        model = LiveModel(None, None)
        bottle = ("bottle", .8, (10, 5, 40, 100))
        label = (.76, (12, 45, 37, 45))
        other = (.85, (100, 40, 30, 50))
        self.assertEqual(model.filter_phones([label, other], [bottle]), [other])
        model.timestamp = .5
        self.assertEqual(model.filter_phones([label], []), [])
        model.timestamp = 1.1
        self.assertEqual(model.filter_phones([label], []), [label])

    def test_eye_timer_and_playback(self):
        frame = av.VideoFrame.from_ndarray(np.zeros((120, 160, 3), np.uint8), format="bgr24")
        resized = av.VideoFrame.from_ndarray(np.zeros((90, 160, 3), np.uint8), format="bgr24")
        with patch("modules.camera.EyeDetector") as detector:
            processor = LiveProcessor(Objects(), (.35, 3, 1, ["closed_eyes", "bottle"]), None, "test", .40)
            self.addCleanup(processor.directory.cleanup)
            eyes = detector.return_value
            with patch("modules.camera.time") as clock:
                for i in range(70):
                    clock.monotonic.return_value = i * .102
                    eyes.read.return_value = (.61, .65 if 3 <= i <= 36 else .15, (5, 5, 95, 95))
                    result = processor.recv(resized if 15 <= i <= 50 else frame)
                    self.assertEqual((result.width, result.height), (160, 120))
            processor.finish()
            processor.finish()
            eyes.close.assert_called_once()
            output = processor.output
            self.assertTrue((output / "report.docx").is_file())
            from docx import Document
            text = " ".join(p.text for p in Document(output / "report.docx").paragraphs)
            self.assertIn("3.37 с", text)
            log = read_log(output)
            self.assertEqual([x["kind"] for x in log], ["closed_eyes"])
            path = safe_file(output, log[0]["clip"])
            preview = playback(path, output)
            self.assertEqual(playback(path, output), preview)
            with av.open(str(preview)) as source:
                self.assertEqual(source.streams.video[0].codec_context.name, "h264")
                self.assertGreater(len(list(source.decode(video=0))), 50)

    def test_archive_path(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                safe_file(Path(folder), str(Path(__file__).resolve()))
