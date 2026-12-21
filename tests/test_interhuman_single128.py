"""CPU checks of the single-codebook InterHuman VQ and its FK boundary."""
from types import SimpleNamespace

import torch

from models.vqvae_interhuman_single import SingleVQ128, SingleNormalizer, pack_motion, fk_layout
from utils.quantizer_state import quantizer_training_state, restore_quantizer_training_state


def test_motion_layout():
    pair = torch.arange(276.).reshape(23, 12)
    x = pack_motion(pair)
    assert x.shape == (270,)
    assert torch.equal(x[:264], pair[:22].flatten())
    assert x[264:].tolist() == [264, 265, 266, 270, 271, 272]
    pair[22, 3:6] = 0
    pair[22, 9:12] = 0
    assert torch.equal(fk_layout(x).reshape_as(pair), pair)
    norm = SingleNormalizer(x, torch.ones_like(x), "cpu")
    assert torch.equal(norm.backward(torch.zeros_like(x)), pair.flatten())


def test_joint_codes_shape_and_resume():
    torch.manual_seed(123)
    args = SimpleNamespace(nb_code=12288, mu=.99)
    net = SingleVQ128(args)
    assert net.quantizer.codebook.shape == (12288, 128)
    assert set(dict(net.named_children())) == {"encoder", "quantizer", "decoder"}
    motion = torch.randn(2, 64, 270, requires_grad=True)
    beta = torch.randn(2, 2, 10, requires_grad=True)
    out, commit, perplexity = net(motion, beta)
    assert out.shape == motion.shape and perplexity.isfinite()
    (out.square().mean() + .02 * commit).backward()
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in
               (beta.grad, motion.grad[..., :264], motion.grad[..., 264:]))
    with torch.no_grad():
        net.eval()
        ids = net.encode(motion)
        assert ids.shape == (2, 16) and ids.dtype == torch.long
        decoded = net.decode(ids, beta)
        torch.testing.assert_close(decoded, net(motion, beta.flatten(1))[0])
        assert not torch.equal(decoded, net.decode(ids, torch.zeros_like(beta)))
        assert torch.equal(ids, net.encode(motion))
        assert net.encode(motion[:, :16]).shape == (2, 4)
        saved = quantizer_training_state(net)
        assert set(saved) == {"quantizer"}
        resumed = SingleVQ128(args)
        resumed.load_state_dict(net.state_dict(), strict=True)
        assert not restore_quantizer_training_state(resumed, saved)
        net.train()
        state = torch.get_rng_state()
        first = net(motion, beta)
        torch.set_rng_state(state)
        second = resumed(motion, beta)
        for a, b in zip(first, second):
            assert torch.equal(a, b)
        assert torch.equal(net.quantizer.codebook, resumed.quantizer.codebook)
        for key, v in quantizer_training_state(net)["quantizer"].items():
            w = quantizer_training_state(resumed)["quantizer"][key]
            assert torch.equal(v, w) if torch.is_tensor(v) else v == w
