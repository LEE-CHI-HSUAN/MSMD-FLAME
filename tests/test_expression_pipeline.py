import tempfile
import unittest
from pathlib import Path

import numpy as np

from msmd.benchmark.diagnostics import cases
from msmd.preprocessing.coefficients import pack_motion, read_track


class ExpressionPipelineTests(unittest.TestCase):
    def test_padding_and_normalization(self):
        mean = np.linspace(0.1, 1.0, 106, dtype=np.float32)
        std = np.linspace(0.1, 0.5, 106, dtype=np.float32)
        expression = np.full((2, 50), 0.5, dtype=np.float32)
        jaw = np.full((2, 3), 0.2, dtype=np.float32)
        for padding in ("zero", "mean"):
            raw = pack_motion(expression, jaw, mean, padding)
            normalized = (raw - mean) / std
            np.testing.assert_array_equal(raw[:, :50], expression)
            np.testing.assert_array_equal(raw[:, 100:103], jaw)
            np.testing.assert_array_equal(normalized[:, 103:], 0)
            expected = (
                -mean[50:100] / std[50:100] if padding == "zero" else np.zeros(50)
            )
            np.testing.assert_allclose(normalized[:, 50:100], np.tile(expected, (2, 1)))
            np.testing.assert_allclose(normalized * std + mean, raw, atol=1e-7)

    def test_missing_frames_fail(self):
        scratch = Path(__file__).resolve().parents[1] / "tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            path = Path(directory) / "motion.npz"
            np.savez(
                path, indices=[0, 2], expression=np.zeros((2, 50)), jaw=np.zeros((2, 3))
            )
            with self.assertRaisesRegex(ValueError, r"missing frames \[1\]"):
                read_track(path, 3, 50)

    def test_one_backend_can_run_independently(self):
        track = np.zeros((2, 50)), np.zeros((2, 3))
        self.assertEqual(
            [case[0] for case in cases(None, track)],
            ["spectre-50-zero", "spectre-50-mean"],
        )


if __name__ == "__main__":
    unittest.main()
