"""Связь предмета с участником без камеры и личных данных."""
import tempfile
import unittest
from pathlib import Path
from threading import RLock
from unittest.mock import Mock

import numpy as np

from modules.pipeline import ClassroomModel, FaceMatcher, Monitor

PERSON = (20, 0, 100, 120)
HAND = [(115, 80)]
NOSE = (70, 30, .95)
HOLDER = (PERSON, HAND, NOSE)
OBJECT = (110, 50, 25, 50)


class HolderTest(unittest.TestCase):
    def process(self, kind, people, names=("А",), enrolled=True):
        model = ClassroomModel.__new__(ClassroomModel)
        model.poses = Mock()
        model.lock = RLock()
        model.people = Mock(side_effect=people)
        model.detect = Mock(return_value=[(kind, .9, OBJECT)])
        matcher = FaceMatcher.__new__(FaceMatcher)
        matcher.enrolled = {"А": [1]} if enrolled else {}
        matcher.extract = Mock(return_value=(np.ones((60, 60, 3), np.uint8), 1, 200))
        matcher.identify = Mock(side_effect=list(names) + [names[-1]] * 20)
        frame = np.zeros((120, 160, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            monitor = Monitor(model, folder, stride=2, face_matcher=matcher)
            for i in range(20):
                monitor.step(frame, i/10, 10)
            matcher.extract.assert_not_called()
            # Хвост записи выходит за время наблюдения и не участвует в сравнении.
            model.detect.return_value = []
            for i in range(20, 30):
                monitor.step(frame, i/10, 10)
            row, = monitor.finish()
            self.assertEqual(row["end"], 1.8)
            self.assertIn(row["identity"], (Path(folder) / "events.csv").read_text())
            self.assertEqual(bool(row["face"]), row["identity"] != "Неизвестный")
            if row["face"]:
                self.assertTrue((Path(folder) / row["face"]).is_file())
            if not enrolled:
                model.people.assert_not_called()
            return row["identity"]

    def test_both_classes_and_two_hands_of_same_person(self):
        for kind in ("bottle", "food"):
            both = (PERSON, HAND + [(123, 80)], NOSE)
            self.assertEqual(self.process(kind, lambda f: [both]), "А")

    def test_table_no_wrist_or_hidden_face(self):
        for person in [(PERSON, [(35, 75)], NOSE), (PERSON, [], NOSE), (PERSON, HAND, (70, 30, .1))]:
            self.assertEqual(self.process("food", lambda f: [person]), "Неизвестный")

    def test_two_people_reaching_even_with_one_hidden_face(self):
        other = ((85, 0, 70, 120), [(129, 70)], (120, 20, .1))
        self.assertEqual(self.process("bottle", lambda f: [HOLDER, other]), "Неизвестный")

    def test_brief_contact(self):
        self.assertEqual(self.process("food", [[HOLDER]] * 2 + [[]] * 8), "Неизвестный")

    def test_conflict_or_no_match(self):
        for names in [("А", "Б"), ("Неизвестный",), ("А", "Неизвестный")]:
            self.assertEqual(self.process("bottle", lambda f: [HOLDER], names), "Неизвестный")

    def test_no_enrollment(self):
        self.assertEqual(self.process("bottle", lambda f: [HOLDER], enrolled=False), "Неизвестный")
