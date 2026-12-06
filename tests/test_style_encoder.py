import unittest
from types import SimpleNamespace

import torch

from inference import infer_style_code
from msmd.models.style_encoder import StyleEncoder_VAE2
from msmd.utils.style_encoding import encode_style


class StyleEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        cls.encoder = StyleEncoder_VAE2(SimpleNamespace(dataset_type='celebv-text-full+ravdess-FLMAE', d_style=16)).eval()
        cls.args = SimpleNamespace(style_enc_model_style='vae2')
        cls.motion = torch.randn(1, 101, 106)

    def test_matches_original_with_hook(self):
        torch.manual_seed(42)
        original = infer_style_code(self.encoder, self.motion, self.args)
        torch.manual_seed(42)
        actual = encode_style(self.encoder, self.motion[:, :100], save_intermediate=True)
        torch.testing.assert_close(actual['feature'], original, rtol=0, atol=0)
        self.assertEqual(actual['intermediate'].shape, (1, 100, 32))
        torch.testing.assert_close(actual['intermediate'].mean(1), torch.cat([actual['mu'], actual['logvar']], dim=-1))

    def test_mean_and_sampling(self):
        x = self.motion[:, :25]
        torch.manual_seed(12)
        first = encode_style(self.encoder, x, mode='sample')
        torch.manual_seed(12)
        second = encode_style(self.encoder, x, mode='sample')
        torch.testing.assert_close(first['feature'], second['feature'], rtol=0, atol=0)
        torch.manual_seed(13)
        third = encode_style(self.encoder, x, mode='sample')
        self.assertFalse(torch.equal(first['feature'], third['feature']))
        mean = encode_style(self.encoder, x, mode='mean')
        torch.testing.assert_close(first['mu'], mean['feature'], rtol=0, atol=0)
        torch.testing.assert_close(third['mu'], mean['feature'], rtol=0, atol=0)

    def test_lengths_and_invalid_values(self):
        for length in (25, 50, 75, 100, 101):
            self.assertEqual(encode_style(self.encoder, self.motion[:, :length], save_intermediate=True)['intermediate'].shape[1], length)
        with self.assertRaises(ValueError):
            encode_style(self.encoder, torch.zeros(1, 600, 106))
        with self.assertRaises(ValueError):
            encode_style(self.encoder, torch.full((1, 1, 106), float('nan')))
        with self.assertRaises(ValueError):
            encode_style(self.encoder, torch.zeros(1, 10, 54))


if __name__ == '__main__':
    unittest.main()
