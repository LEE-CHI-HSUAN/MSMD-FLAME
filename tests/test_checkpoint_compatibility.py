"""Optional real-checkpoint checks; synthetic input unless MSMD_TEST_MOTION is set."""
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from inference import infer_style_code, load_model_and_style_encoder
from msmd.utils.style_encoding import encode_style


@unittest.skipUnless(os.getenv('MSMD_TEST_MODEL_DIR'), 'set MSMD_TEST_MODEL_DIR to run checkpoint checks')
class CheckpointCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model, cls.encoder, cls.args = load_model_and_style_encoder(
            Path(os.environ['MSMD_TEST_MODEL_DIR']), None, 'cpu')
        motion_file = os.getenv('MSMD_TEST_MOTION')
        motion = np.load(motion_file, allow_pickle=False) if motion_file else np.zeros((25, cls.encoder.motion_coef_dim), dtype=np.float32)
        if motion.ndim != 2 or not len(motion) or motion.shape[1] != cls.encoder.motion_coef_dim:
            raise ValueError('MSMD_TEST_MOTION must be normalized [T, encoder input dimension]')
        cls.motion = torch.as_tensor(motion, dtype=torch.float32).unsqueeze(0)

    def test_original_encoder_and_reproducibility(self):
        x = self.motion[:, :100]
        torch.manual_seed(42)
        original = infer_style_code(self.encoder, self.motion, self.args)
        torch.manual_seed(42)
        new = encode_style(self.encoder, x, save_intermediate=True)
        torch.testing.assert_close(new['feature'], original, rtol=0, atol=0)
        self.assertEqual(new['intermediate'].shape[1], x.shape[1])
        mean = encode_style(self.encoder, x, mode='mean')
        torch.testing.assert_close(mean['feature'], new['mu'], rtol=0, atol=0)
        torch.manual_seed(42)
        repeat = encode_style(self.encoder, x)
        torch.testing.assert_close(repeat['feature'], new['feature'], rtol=0, atol=0)
        torch.manual_seed(43)
        other = encode_style(self.encoder, x)
        self.assertFalse(torch.equal(other['feature'], new['feature']))


if __name__ == '__main__':
    unittest.main()
