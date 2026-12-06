import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from msmd.preprocessing.tracker_conversion import convert_tracker_frames


class TrackerConversionTests(unittest.TestCase):
    def write(self, root, index, pitch=0.0, roll=0.0, yaw=0.0):
        np.savez(root / f'{index}.npz', exp=np.full((1, 100), index),
                 jaw_pose=np.array([[0.1 * index, 0, 0]]),
                 cam=np.array([[pitch, roll, yaw, 0, 0, 1]]))

    def test_camera_conversion_and_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root, 0, 0.2, 0.1, 0.3)
            self.write(root, 2, 0.4, 0.2, 0.6)
            motion, raw, meta = convert_tracker_frames(root, 3, max_gap=1)
            self.assertEqual(motion.shape, (3, 106))
            self.assertEqual(meta['interpolated_frames'], [1])
            np.testing.assert_allclose(motion[1, :100], 1)
            expected = Rotation.from_euler('xyz', [0.1, 0.2, 0.3]).as_matrix()
            np.testing.assert_allclose(Rotation.from_rotvec(motion[0, 103:]).as_matrix(), expected, atol=1e-7)
            np.testing.assert_array_equal(raw['valid_indices'], [0, 2])
            with self.assertRaises(ValueError):
                convert_tracker_frames(root, 3)

    def test_missing_endpoints_and_invalid_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root, 1)
            with self.assertRaises(ValueError):
                convert_tracker_frames(root, 3, max_gap=2)
            with self.assertRaises(ValueError):
                convert_tracker_frames(root, 0)


if __name__ == '__main__':
    unittest.main()
