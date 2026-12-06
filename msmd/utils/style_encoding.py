"""Instrument the original encoder without changing its forward pass."""
import torch


@torch.no_grad()
def encode_style(encoder, motion, *, mode='sample', save_intermediate=False):
    if mode not in ('sample', 'mean'):
        raise ValueError('mode must be sample or mean')
    if motion.ndim != 3 or motion.shape[0] != 1 or not motion.shape[1]:
        raise ValueError('Expected nonempty [1, T, D] motion')
    dim = getattr(encoder, 'motion_coef_dim', None)
    if dim is None or motion.shape[-1] != dim:
        raise ValueError(f'Encoder expects {dim} channels; got {motion.shape[-1]}')
    if not torch.isfinite(motion).all():
        raise ValueError('Motion contains NaN or infinity')
    pe = getattr(encoder, 'PE', None)
    if pe is not None and hasattr(pe, 'pe') and motion.shape[1] >= pe.pe.shape[1]:
        raise ValueError(f'This positional encoding indexes by length; maximum is {pe.pe.shape[1] - 1} frames')
    # Only VAE2 has an explicitly verified intermediate and tuple contract here.
    from msmd.models.style_encoder import StyleEncoder_VAE2
    if not isinstance(encoder, StyleEncoder_VAE2):
        raise ValueError(f'Unsupported style encoder: {type(encoder).__name__}')
    captured = []
    handle = None
    if save_intermediate:
        handle = encoder.output_layers.register_forward_hook(lambda module, inputs, output: captured.append(output.detach()))
    try:
        sampled, mu, logvar = encoder(motion)
    finally:
        if handle is not None:
            handle.remove()
    if not all(torch.isfinite(x).all() for x in (sampled, mu, logvar)):
        raise ValueError('Encoder produced non-finite style values')
    return {'feature': sampled if mode == 'sample' else mu, 'mu': mu,
            'logvar': logvar, 'intermediate': captured[0] if captured else None}
