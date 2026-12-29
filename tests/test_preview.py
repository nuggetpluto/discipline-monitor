"""Проверки рамок облачной камеры без доступа к устройству и сети."""
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from modules.browser_camera import Transfer, preview_boxes
from modules.camera import LiveProcessor
from modules.observations import LiveMonitor


class PreviewTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model = Mock(camera=False)
        self.monitor = LiveMonitor(self.model, directory.name, stride=1)
        self.frame = np.zeros((180, 320, 3), dtype=np.uint8)
        self.box = (10, 12, 90, 110)
        self.phones = set()

    def show(self, time, rows):
        self.model.detect.return_value = rows
        self.monitor.step(self.frame, time, 6)
        boxes, self.phones = preview_boxes(self.monitor, time, self.phones)
        return boxes

    def test_phone_flash_and_confirmation(self):
        def phone():
            return [("phone_usage", .92, self.box)]
        self.assertFalse(self.show(0, phone()))
        self.assertFalse(self.show(.17, []))
        self.assertFalse(self.show(.34, phone()))
        initial, = self.show(.5, phone())
        self.assertEqual(initial[:-1], ["Телефон", .92, *self.box, False])
        for tick in range(4, 12):
            self.assertFalse(self.show(tick/6, phone())[0][6])
        confirmed, = self.show(2., phone())
        self.assertTrue(confirmed[6])
        self.assertEqual(confirmed[7], initial[7])
        self.assertFalse(self.show(2.17, []))
        event, = self.monitor.finish()
        self.assertEqual((event["start"], event["end"]), (0, 2))

    def test_blink_hidden_and_eye_timer_unchanged(self):
        for tick in range(19):
            boxes = self.show(tick/6, [("closed_eyes", .93, self.box)])
            self.assertEqual(bool(boxes), tick >= 3)
            if boxes:
                self.assertEqual(boxes[0][6], tick == 18)
        self.assertEqual(self.monitor.finish()[0]["start"], 0.)

    def test_distinct_food_boxes(self):
        other = (190, 10, 45, 80)
        a, b = self.show(0, [("food", .81, self.box), ("food", .7, other)])
        self.assertNotEqual(a[7], b[7])
        match, = self.show(.17, [("food", .62, other)])
        self.assertEqual(match[7], b[7])
        self.assertEqual(match[1], .62)

    def test_two_frames_per_packet_and_new_session(self):
        self.model.detect.side_effect = lambda *args: [("phone_usage", .95, self.box)]
        def factory():
            camera = LiveProcessor(self.model, (.35, 3, 1, ["phone_usage"]), None, None, .4)
            self.addCleanup(camera.directory.cleanup)
            return camera
        transfer = Transfer()
        with patch("modules.browser_camera.decode_image", return_value=self.frame):
            packet = dict(session="first", seq=1, frames=[[0, "", False], [167, "", False]])
            live = transfer.receive(packet, None, factory)
            self.assertEqual(len(transfer.boxes), 1)
            transfer.receive(packet, live, factory)
            self.assertEqual(live.monitor.frame_index, 2)
            second = transfer.receive(dict(session="second", seq=1, frames=[[0, "", False]]), live, factory)
            self.assertTrue(live.closed)
            self.assertFalse(transfer.boxes)
            transfer.receive(dict(session="second", seq=2, frames=[[166, "", False]], done=True), second, factory)
            self.assertFalse(transfer.error)
            self.assertTrue(second.closed)
            self.assertEqual(second.monitor.frame_index, 2)


if __name__ == "__main__":
    unittest.main()
