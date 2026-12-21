"""Two-person InterHuman features with the native SMPL rotations retained."""
import numpy as np
import torch
from torch.nn import functional as F

from dataset.interhuman_smpl_canonical import CanonicalVQWindows, to_view
from models.vqvae_interhuman_single import SingleVQ128, pack_motion
from models.vqvae_interhuman_smpl_raw import RawLoss
from utils.rotation_conversions import rotation_6d_to_matrix

# Both people together. The two pelvis positions already live in the native 270.
NATIVE = 270
VELOCITY = NATIVE + 2 * 21 * 3
CONTACT = VELOCITY + 2 * 22 * 3
DIM = CONTACT + 2 * 4


def composite_features(view, joints):
    """Y-up joints [..., T, 2, 22, 3], metres and forward differences per frame."""
    velocity = joints[..., 1:, :, :, :] - joints[..., :-1, :, :, :]
    feet = [7, 10, 8, 11]
    thresholds = joints.new_tensor([.12, .05, .12, .05])
    contact = (velocity[..., feet, :].square().sum(-1) < .001) & (
        joints[..., :-1, :, feet, 1] < thresholds)
    intervals = torch.cat((velocity.flatten(-3), contact.to(view).flatten(-2)), -1)
    return torch.cat((pack_motion(view), joints[..., 1:, :].flatten(-3),
                      F.pad(intervals, (0, 0, 0, 1))), -1)


def positions(x):
    pelvis = x[..., 264:NATIVE].unflatten(-1, (2, 1, 3))
    body = x[..., NATIVE:VELOCITY].unflatten(-1, (2, 21, 3))
    return torch.cat((pelvis, body), -2)


class CompositeWindows(CanonicalVQWindows):
    feature_dim = DIM
    interval_start = VELOCITY

    def features(self, motion, beta, fk):
        view = to_view(motion, beta, fk)
        pair = fk(view.reshape(-1, view.size(-2), 23, 12), beta.reshape(-1, 20))
        joints = torch.stack(pair, 2).reshape(*view.shape[:-1], 2, 22, 3)
        return composite_features(view, joints)


class CompositeVQ128(SingleVQ128):
    motion_dim = DIM


class CompositeLoss(RawLoss):
    """Keep native FK terms and average reconstruction over all valid scalars."""
    def forward(self, pred, target, beta):
        terms = super().forward(pred[..., :NATIVE], target[..., :NATIVE], beta)
        frames = pred.size(1)
        full = self.Loss(pred[..., :VELOCITY], target[..., :VELOCITY])
        delta = self.Loss(pred[:, :-1, VELOCITY:], target[:, :-1, VELOCITY:])
        n, m = frames * VELOCITY, (frames - 1) * (DIM - VELOCITY)
        terms['main'] = (n * full + m * delta) / (n + m)
        return terms


def direct_interhuman(x, adapter):
    """Serialize one decoded [T,536] clip without substituting FK positions or velocities."""
    x = x.detach().cpu()
    pos = positions(x)
    # The released adapter expects positions in archive coordinates, and
    # interleaved columns of local rotations with identity at the two wrists.
    archive = pos @ adapter.data_utils.trans_matrix.to(pos)
    local = rotation_6d_to_matrix(x[:, 12:264].reshape(len(x), 21, 2, 6)).transpose(1, 2)
    local[:, :, -2:] = torch.eye(3, dtype=x.dtype)
    raw = torch.cat((archive.flatten(-2), local[..., :2].flatten(-3)), -1).numpy()
    pair = adapter.process_loaded_pair(raw[:, 0], raw[:, 1], normalize=False)
    # Both actors share actor 1's heading. Rotate the predicted velocity as
    # a vector, without translation, and keep the continuous contact output.
    _, quat, _ = adapter.interhuman.process_motion_np(raw[:, 0], .001, 0, n_joints=22)
    velocity = x[:-1, VELOCITY:CONTACT].reshape(-1, 2, 22, 3).numpy()
    q = np.broadcast_to(quat, (*velocity.shape[:-1], 4)).copy()
    v = adapter.quaternion.qrot_np(q, velocity)
    out = np.stack(pair, axis=1)
    out[..., 66:132] = v.reshape(len(x)-1, 2, 66)
    out[..., 258:] = x[:-1, CONTACT:].reshape(-1, 2, 4).numpy()
    return ((out - adapter.mean) / adapter.std).reshape(-1, 524)
