import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from msmd.preprocessing.diffposetalk_format import (
    format_diffposetalk_motion, interpolate_rotation_gaps,
)


class DiffPoseTalkFormatTests(unittest.TestCase):
    def setUp(self):
        self.n = 25
        self.expression = np.zeros((self.n, 100))
        self.jaw = np.zeros((self.n, 3))
        angles = np.zeros((self.n, 3))
        angles[:, 0] = np.linspace(-0.2, 0.2, self.n)
        self.head = Rotation.from_euler('xyz', angles).as_matrix()

    def test_output_layout_and_pose_constraints(self):
        motion = format_diffposetalk_motion(self.expression, self.jaw, self.head)
        self.assertEqual(motion.shape, (self.n, 106))
        self.assertTrue(np.isfinite(motion).all())
        jaw_recovered = Rotation.from_rotvec(motion[:, 100:103]).as_euler('XYZ')
        np.testing.assert_allclose(jaw_recovered[:, 1:], 0, atol=1e-7)
        np.testing.assert_allclose(motion[:, :100], self.expression, atol=1e-7)

    def test_reject_misaligned_and_invalid_rotations(self):
        with self.assertRaises(ValueError):
            format_diffposetalk_motion(self.expression, self.jaw[:-1], self.head)
        invalid = self.head.copy()
        invalid[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            format_diffposetalk_motion(self.expression, self.jaw, invalid)

    def test_rotation_gap_interpolation_is_bounded_and_validated(self):
        rotations = self.head[[0, 1, 2, 3, 4]].copy()
        rotations[1:3] = np.nan
        filled, indices = interpolate_rotation_gaps(rotations, max_gap=2)
        self.assertEqual(indices, [1, 2])
        self.assertTrue(np.isfinite(filled).all())
        np.testing.assert_allclose(filled[[0, 4]], rotations[[0, 4]])
        with self.assertRaises(ValueError):
            interpolate_rotation_gaps(rotations, max_gap=1)
        invalid = self.head.copy()
        invalid[0, 0, 0] += 0.5
        with self.assertRaises(ValueError):
            interpolate_rotation_gaps(invalid, max_gap=0)


if __name__ == '__main__':
    unittest.main()
