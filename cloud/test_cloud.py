"""Проверка общей страницы и ограничений Streamlit Cloud на локальных данных."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import cv2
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


if __name__ == "__main__":
    unittest.main()
