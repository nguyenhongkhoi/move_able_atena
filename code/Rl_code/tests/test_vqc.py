"""Kiểm module VQC (MONET 2026-11-30): mô phỏng batch khớp ma trận đầy đủ, gradient, số tham số."""
from __future__ import annotations

import math

import pytest
import torch

from networks.factory import build_actor, build_critic, matched_width, n_params
from networks.fourier_cache_motion import FourierMaskRanker
from networks.vqc import VQC_DEFAULTS, QuantumGaussianActor, QuantumValueNet, VQCircuit, _ring_pairs
from networks.vqc_mask_ranker import VQCFourierContextProposer, VQCMaskRanker


def _ry(a):
    c, s = math.cos(a / 2), math.sin(a / 2)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.complex128)


def _rz(a):
    return torch.tensor([[complex(math.cos(a / 2), -math.sin(a / 2)), 0],
                         [0, complex(math.cos(a / 2), math.sin(a / 2))]], dtype=torch.complex128)


def _kron_all(ms):
    out = ms[0]
    for m in ms[1:]:
        out = torch.kron(out, m)
    return out


def _dense_probabilities(circ: VQCircuit, s: torch.Tensor, readout_y=None) -> torch.Tensor:
    """Tham chiếu: ma trận 2^n × 2^n đầy đủ (qubit 0 = thừa số kron đầu tiên)."""
    n, L = circ.n, circ.L
    phi = circ.angles(s.unsqueeze(0).float())[0].double()           # [L, n, 2]
    th = circ.theta.detach().double()
    H = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / math.sqrt(2)
    psi = torch.zeros(2 ** n, dtype=torch.complex128)
    psi[0] = 1
    psi = _kron_all([H] * n) @ psi
    for l in range(L):
        ms = [_rz(th[l, i, 1].item()) @ _ry(th[l, i, 0].item()) @ _rz(phi[l, i, 1].item()) @ _ry(phi[l, i, 0].item())
              for i in range(n)]
        psi = _kron_all(ms) @ psi
        for a, b in _ring_pairs(n):
            # CZ đối xứng: dựng trên cặp (a, b) qua chéo hóa trên từng trạng thái cơ sở
            d = torch.ones(2 ** n, dtype=torch.complex128)
            for k in range(2 ** n):
                ba = (k >> (n - 1 - a)) & 1
                bb = (k >> (n - 1 - b)) & 1
                if ba and bb:
                    d[k] = -1
            psi = d * psi
    if readout_y is not None:
        psi = _kron_all([_ry(angle.item()) for angle in readout_y]) @ psi
    return psi.abs().square()


def _dense_z(circ: VQCircuit, s: torch.Tensor) -> torch.Tensor:
    n = circ.n
    p = _dense_probabilities(circ, s)
    zs = []
    for i in range(n):
        zs.append(sum(p[k] * (1 - 2 * ((k >> (n - 1 - i)) & 1)) for k in range(2 ** n)))
    for i in range(n - 1):
        zs.append(sum(p[k] * (1 - 2 * ((k >> (n - 1 - i)) & 1)) * (1 - 2 * ((k >> (n - 2 - i)) & 1))
                      for k in range(2 ** n)))
    return torch.stack([torch.as_tensor(z) for z in zs]).float()


@pytest.mark.parametrize("n,L,reupload,shared", [(3, 2, True, False), (4, 3, False, False), (2, 2, True, True)])
def test_batch_sim_matches_dense(n, L, reupload, shared):
    torch.manual_seed(0)
    cfg = dict(VQC_DEFAULTS, n_qubits=n, n_layers=L, reupload=reupload, shared_encoding=shared,
               enc_init_scale=2.0, theta_init_std=1.0)
    circ = VQCircuit(5, cfg)
    s = torch.randn(4, 5)
    z = circ(s)
    assert z.shape == (4, 2 * n - 1)
    for b in range(4):
        assert torch.allclose(z[b], _dense_z(circ, s[b]), atol=1e-5)


def test_initial_state_plus():
    """theta = 0, mã hóa = 0 -> |+>^n: mọi <Z> = 0."""
    cfg = dict(VQC_DEFAULTS, n_qubits=4, n_layers=2, theta_init_std=0.0)
    circ = VQCircuit(3, cfg)
    with torch.no_grad():
        circ.enc.weight.zero_()
    assert torch.allclose(circ(torch.randn(2, 3)), torch.zeros(2, 7), atol=1e-6)


def test_mask_vqc_probabilities_and_gradients():
    torch.manual_seed(7)
    proposer = VQCMaskRanker(153)
    inputs = torch.randn(2, 153)
    logits = proposer(inputs)
    assert logits.shape == (2, 64)
    probabilities = logits.softmax(-1)
    for i, obs in enumerate(inputs):
        dense = _dense_probabilities(proposer.circuit, obs, proposer.readout_y)
        torch.testing.assert_close(probabilities[i], dense.float(), atol=1e-6, rtol=1e-5)
    torch.nn.functional.cross_entropy(logits, torch.tensor([9, 43])).backward()
    for parameter in (proposer.circuit.enc.weight, proposer.circuit.theta, proposer.readout_y):
        assert parameter.grad is not None
        assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0

    reference = FourierMaskRanker(153)
    combined = VQCFourierContextProposer(proposer, reference)
    torch.testing.assert_close(combined(inputs), logits)
    torch.testing.assert_close(combined.context_features(inputs), reference.context_features(inputs))


def test_gradients_and_shapes():
    torch.manual_seed(1)
    cfg = dict(VQC_DEFAULTS, theta_init_std=0.1)
    actor = QuantumGaussianActor(20, 7, cfg, -1.0)
    critic = QuantumValueNet(20, cfg)
    obs = torch.randn(3, 5, 20)                                         # chiều đầu bất kỳ
    d = actor.dist(obs)
    assert d.mean.shape == (3, 5, 7)
    v = critic(obs)
    assert v.shape == (3, 5)
    (d.log_prob(torch.zeros(3, 5, 7)).sum() + v.sum()).backward()
    assert actor.circuit.theta.grad.abs().sum() > 0
    assert actor.circuit.enc.weight.grad.abs().sum() > 0
    assert critic.circuit.theta.grad.abs().sum() > 0
    actor.set_bias(2, 1.1)
    assert abs(actor.out.bias[2].item() - 1.1) < 1e-6


def test_param_counts_and_matched_mlp():
    d, a = 195, 19
    base = {"actor_hidden": [256, 256], "critic_hidden": [256, 256], "activation": "tanh",
            "log_std_init": -1.0, "ortho_init": True, "vqc": {}}
    qa = build_actor(d, a, dict(base, type="vqc"))
    qc = build_critic(d, dict(base, type="vqc"))
    # mạch 2nL = 64, mã hóa (d+1)·64, đầu ra 15·19+19, log_std 19
    assert n_params(qa) == 64 + (d + 1) * 64 + 15 * a + a + a
    assert n_params(qc) == 64 + (d + 1) * 64 + 2
    ma = build_actor(d, a, dict(base, type="mlp_matched"))
    mc = build_critic(d, dict(base, type="mlp_matched"))
    assert abs(n_params(ma) - n_params(qa)) / n_params(qa) < 0.03
    assert abs(n_params(mc) - n_params(qc)) / n_params(qc) < 0.03
    assert type(build_critic(d, dict(base, type="hybrid"))).__name__ == "ValueNet"
    assert matched_width(10, 1, 1, 10 * 4 + 4 + 4 + 1) == 4


def test_lagppo_with_vqc():
    from agents.lagppo import LagPPO
    cfg = {"ppo": {"lr": 1e-3}, "network": {"type": "vqc", "actor_hidden": [8], "critic_hidden": [8],
                                             "activation": "tanh", "log_std_init": -1.0,
                                             "vqc": {"n_qubits": 3, "n_layers": 2}}}
    ag = LagPPO(12, 5, cfg, torch.device("cpu"))
    assert ag.net_info["net_type"] == "vqc" and ag.net_info["n_critics"] == 2
    out = ag.act(ag.norm(torch.randn(4, 12)))
    assert out[0].shape == (4, 5)
