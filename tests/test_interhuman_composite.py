from types import SimpleNamespace

import torch

from models.interhuman_composite import (CompositeVQ128, CompositeWindows, composite_features,
                                         positions, VELOCITY, CONTACT, DIM)


def test_composite_order_and_boundary():
    joints = torch.zeros(2, 4, 2, 22, 3)
    joints[:, :, 1, :, 2] = 2
    joints[:, 1:, 0, 7, 0] = .04
    joints[:, :, 0, 10, 1] = .051
    joints[:, :, 1, 8, 1] = .119
    joints[:, :, 1, 11, 1] = .05
    view = torch.zeros(2, 4, 276)
    view[..., 272] = 2
    x = composite_features(view, joints)
    assert x.shape == (2, 4, 536)
    torch.testing.assert_close(positions(x), joints)
    torch.testing.assert_close(x[:, :-1, VELOCITY:CONTACT], joints.diff(dim=1).flatten(-3))
    assert x[0, 0, CONTACT:].tolist() == [0, 0, 1, 1, 1, 1, 1, 0]
    assert x[0, 1, CONTACT:].tolist() == [1, 0, 1, 1, 1, 1, 1, 0]
    data = object.__new__(CompositeWindows)
    data.mean, data.std = torch.ones(DIM), torch.ones(DIM)
    for raw in (x, x[0]):
        norm = data.normalize(raw)
        assert not norm[..., -1, VELOCITY:].any()
        torch.testing.assert_close(norm[..., :-1, :], raw[..., :-1, :] - 1)
        torch.testing.assert_close(norm[..., -1, :VELOCITY], raw[..., -1, :VELOCITY] - 1)


def test_one_code_and_shape_only():
    net = CompositeVQ128(SimpleNamespace(nb_code=64, mu=.99))
    x = torch.randn(2, 16, DIM, requires_grad=True)
    beta = torch.randn(2, 2, 10, requires_grad=True)
    y, commit, _ = net(x, beta)
    assert y.shape == x.shape
    (y.square().mean() + .02 * commit).backward()
    for grad in (beta.grad, *x.grad.split([270, 126, 132, 8], dim=-1)):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    net.eval()
    ids = net.encode(x)
    assert ids.shape == (2, 4)
    torch.testing.assert_close(net.decode(ids, beta), net(x, beta)[0])
