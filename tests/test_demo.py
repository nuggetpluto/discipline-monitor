"""Проверка интерфейса, локального видео и результатов без камеры и внешних сервисов."""

import csv
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
from docx import Document
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class DemoTest(unittest.TestCase):
    def setUp(self):
        local = patch.dict(os.environ, DISCIPLINE_MODELS=str(ROOT / "models"),
                           DISCIPLINE_ENROLLMENT="", YOLO_OFFLINE="true")
        local.start()
        self.addCleanup(local.stop)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def button(self, label):
        return next(button for button in self.app.button if button.label == label)

    def test_demo_and_downloads(self):
        self.assertFalse(self.button("Запустить").disabled)
        self.button("Запустить").click().run()
        job = self.app.session_state["job"]
        job.worker.join(180)
        frame, rows, error, done = job.snapshot()
        if not done:
            job.stop.set()
            self.fail("Время ожидания обработки истекло")
        self.addCleanup(job.directory.cleanup)
        self.assertIsNone(error)
        self.assertIsNotNone(frame)
        self.assertEqual([row["kind"] for row in rows], ["food", "food"])
        for row in rows:
            self.assertLess(row["start"], row["end"])
            video = cv2.VideoCapture(str(job.output / row["clip"]))
            try:
                self.assertTrue(video.read()[0])
            finally:
                video.release()
        with (job.output / "events.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual([r["clip"] for r in csv.DictReader(stream)], [r["clip"] for r in rows])
        report = Document(job.output / "report.docx")
        self.assertEqual(len(report.tables[0].rows), len(rows) + 1)
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.metric[0].value, "2")
        self.assertEqual({button.label for button in self.app.get("download_button")},
                         {"Скачать фрагмент", "Скачать журнал CSV", "Скачать отчёт Word"})
        self.button("Очистить журнал").click().run()
        self.assertFalse(job.output.exists())
        self.assertEqual(self.app.metric[0].value, "0")

    def test_invalid_url(self):
        self.app.radio[0].set_value("Видеопоток по URL").run()
        self.app.text_input[0].set_value("https://[bad").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.button("Запустить").disabled)


if __name__ == "__main__":
    unittest.main()
