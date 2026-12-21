"""One motion token per four frames of a two-person InterHuman sequence."""
import torch
from torch import nn

from models.encdec import Decoder, Encoder
from models.quantize_cnn import QuantizeEMAReset
from models.vqvae_interhuman_smpl_raw import RawNormalizer


def pack_motion(x):
    """Keep the 44 rotations and both pelvis positions in the Y-up model view."""
    if x.shape[-2:] == (23, 12):
        x = x.flatten(-2)
    if x.shape[-1] != 276:
        raise ValueError("Expected 23x12 or flattened 276D SMPL view")
    return torch.cat((x[..., :267], x[..., 270:273]), dim=-1)


def fk_layout(x):
    """Restore the unused slots only at the boundary of the existing FK API."""
    if x.shape[-1] != 270:
        raise ValueError("Expected 264 rotations and 6 pelvis coordinates")
    zeros = torch.zeros_like(x[..., :3])
    return torch.cat((x[..., :267], zeros, x[..., 267:], zeros), dim=-1)


class SingleNormalizer(RawNormalizer):
    def backward(self, x):
        return fk_layout(super().backward(x))


class SingleVQ128(nn.Module):
    """Shape enters the decoder only, as two concatenated 10D SMPL betas."""
    motion_dim = 270
    temporal_downsample = 4
    channel_names = ("motion",)

    def __init__(self, args):
        super().__init__()
        self.num_code = args.nb_code
        blocks = dict(down_t=2, stride_t=2, width=512, depth=3,
                      dilation_growth_rate=3, activation="relu", norm=None)
        self.encoder = Encoder(self.motion_dim, 128, **blocks)
        self.quantizer = QuantizeEMAReset(self.num_code, 128, args)
        self.decoder = Decoder(self.motion_dim, 128 + 20, **blocks)

    def _features(self, motion):
        if motion.ndim != 3 or motion.size(-1) != self.motion_dim or motion.size(1) % 4:
            raise ValueError(f"Expected [B,T,{self.motion_dim}] with T divisible by four")
        return self.encoder(motion.transpose(1, 2))

    def encode(self, motion):
        z = self._features(motion)
        ids = self.quantizer.quantize(z.transpose(1, 2).reshape(-1, 128))
        return ids.reshape(z.size(0), z.size(2))

    def _decode(self, z, beta):
        if beta.shape not in ((z.size(0), 2, 10), (z.size(0), 20)):
            raise ValueError("Expected paired betas [B,2,10] or [B,20]")
        shape = beta.reshape(z.size(0), 20, 1).expand(-1, -1, z.size(2))
        return self.decoder(torch.cat((z, shape), dim=1)).transpose(1, 2)

    def decode(self, ids, beta):
        if ids.ndim != 2:
            raise ValueError("Expected one integer code per time step, [B,T/4]")
        return self._decode(self.quantizer.dequantize(ids).transpose(1, 2), beta)

    def forward(self, motion, beta):
        z, commit, perplexity = self.quantizer(self._features(motion))
        return self._decode(z, beta), commit, perplexity
