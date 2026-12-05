"""Kiểm bộ đề xuất MPS: co tensor khớp cách tính từng mask, chuẩn hóa Born, khởi tạo đều, quy ước bit."""
from __future__ import annotations

import math

import pytest
import torch

from networks.mps_mask_ranker import MPSMaskRanker


@pytest.mark.parametrize("bond", [1, 2, 4, 8])
def test_amplitudes_match_bruteforce(bond):
    torch.manual_seed(0)
    model = MPSMaskRanker(11, antennas=6, bond=bond)
    with torch.no_grad():
        model.generator[-1].weight.normal_(std=.3)                      # tensor phụ thuộc đầu vào thật sự
    x = torch.randn(3, 11)
    psi = model.amplitudes(x)
    A = model.tensors(x)
    for m in range(64):
        bits = [(m >> n) & 1 for n in range(6)]                      # bit n của ID mask = anten n
        expect = model.left.expand(3, 1, bond)
        for n, b in enumerate(bits):
            expect = expect @ A[:, n, b]
        expect = (expect @ model.right).squeeze(-1)
        torch.testing.assert_close(psi[:, m], expect, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("bond", [1, 4, 8])
def test_born_normalized_and_uniform_at_init(bond):
    torch.manual_seed(1)
    model = MPSMaskRanker(9, antennas=6, bond=bond)
    with torch.no_grad():
        model.generator[-1].weight.zero_()
    logp = model(torch.randn(5, 9))
    torch.testing.assert_close(logp.exp().sum(-1), torch.ones(5), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(logp, torch.full_like(logp, -math.log(64)), rtol=0, atol=1e-4)


def test_gradient_reaches_every_bond_entry():
    torch.manual_seed(2)
    model = MPSMaskRanker(7, antennas=6, bond=4)
    target = torch.softmax(torch.randn(4, 64), -1)
    loss = -(target * model(torch.randn(4, 7))).sum(-1).mean()
    loss.backward()
    # mọi phần tử của tensor nền nhận gradient (không kẹt ở kênh (0, 0) như khởi tạo e_0)
    assert (model.base.grad.abs() > 0).float().mean() > .99
