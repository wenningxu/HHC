"""Left/right mirror of native-SMPL InterHuman archive motion.

Archive layout ``motion30 [T,23,12]`` (z-up, native SMPL translation):
rows 0..21 hold each person's local joint rotation as 6D (person1 [:6],
person2 [6:]); row 22 holds ``[p1 trans, p1 vel, p2 trans, p2 vel]``.

Mirroring reflects the world through the x=0 plane (which contains the up
axis): every local rotation becomes ``M R M`` with ``M=diag(-1,1,1)`` and
left/right joints exchange slots.  SMPL places the pelvis at
``trans + J0(beta)``, so the translation is reflected about the pelvis, not
the origin.  Betas and person order are unchanged; SMPL's template is only
approximately symmetric, so FK of the mirrored pose matches the mirrored
joints up to that asymmetry (measured, not assumed zero).
"""

import torch

from utils.rotation_conversions import matrix_to_rotation_6d, rotation_6d_to_matrix

LEFT = (1, 4, 7, 10, 13, 16, 18, 20)
RIGHT = (2, 5, 8, 11, 14, 17, 19, 21)
JOINT_PERMUTATION = list(range(22))
for _left, _right in zip(LEFT, RIGHT):
    JOINT_PERMUTATION[_left], JOINT_PERMUTATION[_right] = _right, _left
_SIGN = torch.tensor([-1., 1., 1.])


def mirror_archive_motion(motion, beta, fk):
    """Mirror ``motion [T,23,12]`` for betas ``[2,10]`` using ``fk.rest``."""
    frames = motion.shape[0]
    sign = _SIGN.to(motion)
    rotations = rotation_6d_to_matrix(motion[:, :22].reshape(frames, 22, 2, 6))
    rotations = rotations * sign[:, None] * sign[None, :]
    rotations = rotations[:, JOINT_PERMUTATION]
    out = motion.clone()
    out[:, :22] = matrix_to_rotation_6d(rotations).reshape(frames, 22, 12)
    pelvis_rest = fk.rest(beta.reshape(2, 10).to(motion))[:, 0]
    for person in range(2):
        base = person * 6
        trans = motion[:, 22, base:base + 3]
        out[:, 22, base:base + 3] = (trans + pelvis_rest[person]) * sign - pelvis_rest[person]
        out[:, 22, base + 3:base + 6] = motion[:, 22, base + 3:base + 6] * sign
    return out


_CAPTION_SWAP = {'left': 'right', 'right': 'left',
                 'clockwise': 'counterclockwise', 'counterclockwise': 'clockwise',
                 'anticlockwise': 'clockwise', 'counter-clockwise': 'clockwise',
                 'anti-clockwise': 'clockwise'}
_CAPTION_PATTERN = None


def mirror_caption(text):
    """Swap whole words left/right and clockwise/counterclockwise in one pass."""
    import re
    global _CAPTION_PATTERN
    if _CAPTION_PATTERN is None:
        words = sorted(_CAPTION_SWAP, key=len, reverse=True)
        _CAPTION_PATTERN = re.compile(r'\b(' + '|'.join(map(re.escape, words)) + r')\b',
                                      re.IGNORECASE)

    def replace(match):
        word = match.group(0)
        swapped = _CAPTION_SWAP[word.lower()]
        if word.isupper():
            return swapped.upper()
        if word[0].isupper():
            return swapped[0].upper() + swapped[1:]
        return swapped
    return _CAPTION_PATTERN.sub(replace, text)
