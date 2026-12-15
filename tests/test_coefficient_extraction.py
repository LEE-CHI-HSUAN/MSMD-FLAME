import pickle
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from msmd.preprocessing.coefficients import read_track
from msmd.preprocessing.extraction import extract_coefficients


class FakeTracker:
    backend = "fake"

    def __init__(self, channels):
        self.channels = channels

    def track(self, video, export):
        np.savez(
            export,
            indices=np.arange(video.frame_count),
            expression=np.ones((video.frame_count, self.channels), np.float32),
            jaw=np.zeros((video.frame_count, 3), np.float32),
        )
        return read_track(export, video.frame_count, self.channels)


class CoefficientExtractionTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[1] / "tmp"
        scratch.mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.video = self.root / "silent.mp4"
        writer = cv2.VideoWriter(
            str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (32, 32)
        )
        self.assertTrue(writer.isOpened())
        try:
            writer.write(np.zeros((32, 32, 3), np.uint8))
        finally:
            writer.release()
        self.basis = self.root / "basis.pkl"
        self.model = {
            "f": np.array([[0, 1, 2]]),
            "v_template": np.zeros((3, 3)),
            "shapedirs": np.zeros((3, 3, 400)),
        }
        self.basis.write_bytes(pickle.dumps(self.model))
        patcher = patch(
            "msmd.preprocessing.video.execute",
            side_effect=lambda *args: shutil.copyfile(self.video, args[-1]),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_silent_video_and_both_native_widths(self):
        for width in (50, 100):
            with self.subTest(width=width):
                result = extract_coefficients(
                    self.video,
                    self.root / str(width),
                    FakeTracker(width),
                    self.basis,
                    self.basis,
                )
                raw = np.load(result.raw_motion)
                self.assertEqual(raw.shape, (1, 106))
                np.testing.assert_array_equal(raw[0, :width], 1)
                np.testing.assert_array_equal(raw[0, width:], 0)
                self.assertIsNone(result.normalized_motion)
                self.assertTrue(result.native.is_file())

    def test_basis_failure_preserves_native_export(self):
        mismatch = self.root / "mismatch.pkl"
        self.model["shapedirs"][0, 0, 300] = 1
        mismatch.write_bytes(pickle.dumps(self.model))
        output = self.root / "failed"
        with self.assertRaises(AssertionError):
            extract_coefficients(
                self.video, output, FakeTracker(50), self.basis, mismatch
            )
        self.assertTrue((output / "native.npz").exists())
        self.assertFalse((output / "motion_raw.npy").exists())

    def test_stats_enable_normalized_output_and_mean_fill(self):
        stats = self.root / "stats.npz"
        np.savez(
            stats,
            exp_mean=np.full(100, 0.25),
            exp_std=np.full(100, 0.5),
            pose_mean=np.full(6, 0.125),
            pose_std=np.full(6, 0.5),
        )
        result = extract_coefficients(
            self.video,
            self.root / "normalized",
            FakeTracker(50),
            self.basis,
            self.basis,
            stats_path=stats,
            padding="mean",
        )
        np.testing.assert_array_equal(np.load(result.raw_motion)[0, 50:100], 0.25)
        np.testing.assert_array_equal(np.load(result.raw_motion)[0, 103:], 0.125)
        normalized = np.load(result.normalized_motion)[0]
        np.testing.assert_array_equal(normalized[:50], 1.5)
        np.testing.assert_array_equal(normalized[50:100], 0)
        np.testing.assert_array_equal(normalized[103:], 0)
