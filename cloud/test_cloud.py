"""Запуск из корня проекта с зависимостями из cloud/requirements.txt."""

import csv
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
from docx import Document
from streamlit.testing.v1 import AppTest


class CloudDemoTest(unittest.TestCase):
    def test_threshold_and_downloads(self):
        app = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py")), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.get("file_uploader"))
        for level, expected in [(0.35, 2), (0.55, 1), (0.8, 0)]:
            threshold = next(x for x in app.slider if x.label == "Порог уверенности")
            threshold.set_value(level).run()
            self.assertNotIn("result", app.session_state)
            next(x for x in app.button if x.label == "Запустить").click().run()
            self.assertFalse(app.exception)
            frames, rows, files = app.session_state["result"]
            self.assertEqual(len(frames), 82)
            self.assertEqual(len(rows), expected)
            self.assertEqual(app.metric[0].value, str(expected))
            self.assertEqual(len(app.get("download_button")), 3 if expected else 2)
            log = list(csv.DictReader(StringIO(files["events.csv"].decode("utf-8-sig"))))
            self.assertEqual(len(log), expected)
            self.assertEqual(len(Document(BytesIO(files["report.docx"])).tables[0].rows), expected + 1)
            for record in log:
                self.assertEqual((record["kind"], record["start"], record["end"]), ("food", "0.2", "4.0"))
                with TemporaryDirectory() as tmp:
                    clip = Path(tmp) / "clip.mp4"
                    clip.write_bytes(files[record["clip"]])
                    video = cv2.VideoCapture(str(clip))
                    try:
                        self.assertTrue(video.read()[0])
                    finally:
                        video.release()
        next(x for x in app.button if x.label == "Очистить журнал").click().run()
        self.assertNotIn("result", app.session_state)
        self.assertFalse(app.get("download_button"))
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
