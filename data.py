import os

import torch

DT = 0.1
OMEGA = (1.0, 3.0)
GAMMA = (0.05, 0.5)
SNIP_LEN = 4
HORIZON = 50
NOISE = float(os.environ.get("ICL_NOISE", 0.1))
K_MAX = 32


def sample_params(n, g=None):
    omega = OMEGA[0] + (OMEGA[1] - OMEGA[0]) * torch.rand(n, generator=g)
    gamma = GAMMA[0] + (GAMMA[1] - GAMMA[0]) * torch.rand(n, generator=g)
    return omega, gamma


def transition(omega, gamma, dt=DT):
    A = torch.zeros(len(omega), 2, 2)
    A[:, 0, 1] = 1.0
    A[:, 1, 0] = -omega**2
    A[:, 1, 1] = -2 * gamma
    return torch.linalg.matrix_exp(A * dt)


def roll(M, s0, steps):
    out = [s0]
    for _ in range(steps):
        out.append(torch.einsum("...ij,...j->...i", M, out[-1]))
    return torch.stack(out, -2)


def make_batch(n, k, snip_len=SNIP_LEN, horizon=HORIZON, noise=NOISE, g=None):
    omega, gamma = sample_params(n, g)
    M = transition(omega, gamma)
    ctx_true = roll(M[:, None], torch.randn(n, k, 2, generator=g), snip_len - 1)
    q_true = roll(M, torch.randn(n, 2, generator=g), horizon)
    ctx = ctx_true + noise * torch.randn(ctx_true.shape, generator=g)
    q_obs = q_true + noise * torch.randn(q_true.shape, generator=g)
    return dict(ctx=ctx, q_true=q_true, q_obs=q_obs, omega=omega, gamma=gamma, M=M)


def tokens(ctx, query):
    """ctx (n,k,L,2), query (n,m,2) -> inputs (n,T,3), targets (n,T,2), mask (n,T)"""
    n, k, L, _ = ctx.shape
    seq = torch.cat([ctx.reshape(n, k * L, 2), query], 1)
    T = seq.shape[1]
    flag = torch.zeros(n, T, 1)
    flag[:, 0 : k * L : L] = 1
    flag[:, k * L] = 1
    mask = torch.ones(T)
    mask[L - 1 : k * L : L] = 0
    mask[-1] = 0
    return torch.cat([seq, flag], -1), seq.roll(-1, 1), mask.expand(n, T)

