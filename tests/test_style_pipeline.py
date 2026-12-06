import unittest
import numpy as np
from msmd.preprocessing.motion_preparation import prepare_motion, resample_motion


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.stats = {'exp_mean': np.ones(100), 'exp_std': np.full(100, 2),
                      'pose_mean': np.full(6, 3), 'pose_std': np.full(6, 4)}

    def test_training_normalization_and_order(self):
        motion = np.concatenate([np.full((2, 100), 5), np.full((2, 6), 11)], axis=1)
        result = prepare_motion(motion, input_kind='raw', expected_dim=106, stats=self.stats)
        np.testing.assert_allclose(result, 2)

    def test_resampling_matches_dataset_interpolation(self):
        from scipy.interpolate import interp1d
        motion = np.arange(180, dtype=np.float32).reshape(30, 6)
        expected = interp1d(np.linspace(0, 1, 30), motion, axis=0)(np.linspace(0, 1, 25))
        np.testing.assert_allclose(resample_motion(motion, 30, 25), expected, rtol=1e-6)
        with self.assertRaises(ValueError):
            resample_motion(motion, 0, 25)
        with self.assertRaises(ValueError):
            resample_motion(motion[:1], 30, 25)

    def test_normalized_does_not_normalize_again(self):
        x = np.ones((3, 54))
        np.testing.assert_array_equal(prepare_motion(x, input_kind='normalized', expected_dim=54), x)
        with self.assertRaises(ValueError):
            prepare_motion(x, input_kind='normalized', expected_dim=54, stats=self.stats)

    def test_reject_invalid_inputs(self):
        for x in (np.empty((0, 106)), np.ones((2, 54)), np.full((2, 106), np.nan)):
            with self.assertRaises(ValueError):
                prepare_motion(x, input_kind='raw', expected_dim=106, stats=self.stats)
        with self.assertRaises(ValueError):
            prepare_motion(np.ones((2, 106)), input_kind='raw', expected_dim=106)
        with self.assertRaises(ValueError):
            prepare_motion(np.ones((2, 54)), input_kind='raw', expected_dim=54, stats=self.stats)


if __name__ == '__main__':
    unittest.main()
