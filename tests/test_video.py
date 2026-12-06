import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from msmd.preprocessing.video import inspect_video


class VideoTests(unittest.TestCase):
    def test_decode_synthetic_video(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25, (32, 24))
            self.assertTrue(writer.isOpened())
            for i in range(5):
                writer.write(np.full((24, 32, 3), i * 40, dtype=np.uint8))
            writer.release()
            info, decoded = inspect_video(path)
            self.assertEqual(decoded, 5)
            self.assertEqual((info.width, info.height), (32, 24))
            self.assertAlmostEqual(info.fps, 25)

    def test_missing_and_invalid_video(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.mp4'
            with self.assertRaises(FileNotFoundError):
                inspect_video(path)
            path.write_bytes(b'not a video')
            with self.assertRaises(ValueError):
                inspect_video(path)


if __name__ == '__main__':
    unittest.main()
