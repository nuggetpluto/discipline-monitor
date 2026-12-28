"""Проверка общей страницы и ограничений Streamlit Cloud на локальных данных."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import cv2
import numpy as np
from unittest.mock import Mock, patch
from modules.enrollment import add_sample, build_matcher
from modules.pipeline import Monitor
from docx import Document
from streamlit.testing.v1 import AppTest
from cloud.inputs import EXAMPLE, supported, prepare


class CloudDemoTest(unittest.TestCase):
    def test_threshold_and_downloads(self):
        app = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py")), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual([x.label for x in app.tabs], ["Мониторинг", "Лица", "Отчёт и файлы"])
        self.assertEqual(len(app.radio[0].options), 4)
        for level, expected in [(0.35, 2), (0.55, 1), (0.8, 0)]:
            threshold = next(x for x in app.slider if x.label == "Порог уверенности")
            threshold.set_value(level).run()
            next(x for x in app.button if x.label == "Запустить").click().run()
            self.assertFalse(app.exception)
            job = app.session_state["job"]
            job.worker.join(60)
            self.assertTrue(job.done)
            self.assertIsNone(job.error)
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(job.rows), expected)
            self.assertEqual(app.metric[0].value, str(expected))
            self.assertEqual(len(app.get("download_button")), 3 if expected else 2)
            with (job.output / "events.csv").open(encoding="utf-8-sig") as src:
                log = list(csv.DictReader(src))
            self.assertEqual(len(log), expected)
            self.assertEqual(len(Document(job.output / "report.docx").tables[0].rows), expected + 1)
            for record in log:
                self.assertEqual((record["kind"], record["start"], record["end"]), ("food", "0.2", "4.0"))
                video = cv2.VideoCapture(str(job.output / record["clip"]))
                self.assertTrue(video.read()[0])
                video.release()
        next(x for x in app.button if x.label == "Очистить журнал").click().run()
        self.assertFalse(app.get("download_button"))
        app.radio[0].set_value("Видео из файла").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.get("file_uploader"))

    def test_source_limits(self):
        self.assertTrue(supported(EXAMPLE))
        for bad in ("http://localhost/test.mp4", "file:///test.mp4", EXAMPLE+"?key=1", EXAMPLE+".m3u8"):
            self.assertFalse(supported(bad))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "input.mp4"
            path.write_bytes((Path(__file__).resolve().parents[1] / "demo/food.mp4").read_bytes())
            cap = cv2.VideoCapture(str(prepare(path, directory, Event())))
            self.assertEqual(cap.get(7), 82)
            cap.release()


    def test_formats(self):
        for ext, codec in (("avi", "MJPG"), ("mkv", "mp4v"), ("mov", "mp4v"), ("mp4", "mp4v")):
            with self.subTest(ext=ext), TemporaryDirectory() as tmp:
                self.assertTrue(supported(EXAMPLE[:-3] + ext))
                directory = Path(tmp)
                path = directory / ("input." + ext)
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 10, (160, 120))
                self.assertTrue(writer.isOpened())
                for i in range(20):
                    writer.write(np.full((120, 160, 3), i * 10, np.uint8))
                writer.release()
                reader = cv2.VideoCapture(str(prepare(path, directory, Event())))
                try:
                    self.assertTrue(reader.read()[0])
                    self.assertEqual(reader.get(7), 20)
                finally:
                    reader.release()

    def test_journal_and_buffer(self):
        app = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py")), default_timeout=60).run()
        next(x for x in app.slider if x.label == "Буфер записи, с").set_value(30).run()
        next(x for x in app.button if x.label == "Запустить").click().run()
        job = app.session_state["job"]
        job.worker.join(60)
        self.assertEqual(job.settings[1], 30)
        app.run()
        next(x for x in app.button if x.label == "▶ 2").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[-1].value, 2)

    def test_session_samples(self):
        data = cv2.imencode(".png", np.zeros((90, 90, 3), np.uint8))[1].tobytes()
        samples = {}
        with patch("modules.enrollment.FaceMatcher") as make:
            make.return_value.enrolled = {}
            make.return_value.extract.return_value = (None, np.ones(128), 1)
            for name in ("А", "Б"):
                add_sample(samples, name, data, None)
            for name in ("А", "=123", "Неизвестный", "Участник-1"):
                with self.assertRaises(ValueError):
                    add_sample(samples, name, data, None)
            make.return_value.extract.return_value = None
            with self.assertRaises(ValueError):
                add_sample(samples, "В", data, None)
            matcher = build_matcher(None, None, samples)
            self.assertEqual(set(matcher.enrolled), {"А", "Б"})
            matcher.enrolled.clear()
            self.assertEqual(len(samples), 2)
            self.assertIsNone(build_matcher(None, None, {}))

    def test_reopened_clip_includes_start_and_excludes_tail(self):
        with TemporaryDirectory() as tmp:
            model, matcher = Mock(), Mock()
            samples = []
            def compare(frames):
                samples.extend(int(x[30, 30].mean()) for x in frames)
                return "Тест", np.zeros((60, 60, 3), np.uint8)
            matcher.choose.side_effect = compare
            monitor = Monitor(model, tmp, buffer=3, stride=1, face_matcher=matcher)
            for i in range(54):
                model.detect.return_value = [("phone_usage", .95, (10, 10, 80, 80))] if 5 <= i <= 25 else []
                monitor.step(np.full((120, 160, 3), i*4, np.uint8), i/10, 10)
            matcher.choose.assert_not_called()
            with patch("modules.pipeline.cv2.VideoCapture", wraps=cv2.VideoCapture) as opened:
                row, = monitor.finish()
                opened.assert_called_once_with(str(Path(tmp)/row["clip"]))
            self.assertTrue((Path(tmp)/row["face"]).is_file())
            self.assertEqual(row["identity"], "Тест")
            np.testing.assert_allclose(samples, [20, 60, 100], atol=8)


if __name__ == "__main__":
    unittest.main()
