import argparse
import copy
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import DT, GAMMA, HORIZON, K_MAX, NOISE, OMEGA, make_batch, roll, tokens, transition


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class ICLTransformer(nn.Module):
    def __init__(self, d=128, layers=4, heads=4, max_len=256):
        super().__init__()
        self.read_in = nn.Linear(3, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.read_out = nn.Linear(d, 2)

    def forward(self, x, hidden=False):
        """hidden=True also returns the final (layer-normed) hidden state;
        hidden="all" returns the residual stream after the embedding and after each block."""
        h = self.read_in(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        hs = [h]
        for b in self.blocks:
            h = b(h)
            hs.append(h)
        out = self.read_out(self.ln(h))
        if hidden == "all":
            return out, hs
        return (out, self.ln(h)) if hidden else out


def masked_mse(pred, y, m):
    return (((pred - y) ** 2).mean(-1) * m).sum() / m.sum()


@torch.no_grad()
def rollout(model, ctx, s0, H=HORIZON):
    x, _, _ = tokens(ctx, s0[:, None])
    dev = next(model.parameters()).device
    x, out = x.to(dev), []
    for _ in range(H):
        p = model(x)[:, -1]
        out.append(p)
        x = torch.cat([x, F.pad(p, (0, 1))[:, None]], 1)
    return torch.stack(out, 1).cpu()


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ---- per-instance LoRA (all instances adapted in parallel, one adapter each) ----

class LoRA(nn.Module):
    def __init__(self, base, n, r):
        super().__init__()
        self.base, self.idx = base, None
        self.A = nn.Parameter(torch.randn(n, r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(n, base.out_features, r, device=base.weight.device))

    def forward(self, x):
        z = torch.einsum("bti,bri->btr", x, self.A[self.idx])
        return self.base(x) + torch.einsum("btr,bor->bto", z, self.B[self.idx])


def set_idx(model, idx):
    for m in model.modules():
        if isinstance(m, LoRA):
            m.idx = idx


def adapt_lora(model, ctx, steps=200, lr=1e-3, r=4, layers=("qkv", "proj"), holdout=True):
    """Per-instance adapters. With holdout and k >= 2 the last snippet is held out and each
    instance keeps the adapter with the lowest held-out loss (step 0 = no adaptation)."""
    n, k, L, _ = ctx.shape
    dev = next(model.parameters()).device
    m = copy.deepcopy(model).requires_grad_(False)
    for blk in m.blocks:
        for name in layers:
            setattr(blk, name, LoRA(getattr(blk, name), n, r))
    every = torch.arange(n, device=dev)
    if k == 0:
        set_idx(m, every)
        return m
    hold = holdout and k >= 2
    tr = ctx[:, : k - 1] if hold else ctx
    kt = tr.shape[1]
    x, y, msk = (t.to(dev) for t in tokens(torch.zeros(n * kt, 0, L, 2), tr.reshape(n * kt, L, 2)))
    rows = every.repeat_interleave(kt)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    if hold:
        xv, yv, mv = (t.to(dev) for t in tokens(torch.zeros(n, 0, L, 2), ctx[:, -1]))
        best = [p.detach().clone() for p in params]
        best_loss = torch.full((n,), float("inf"), device=dev)
    for s in range(steps + 1):
        if hold:
            with torch.no_grad():
                set_idx(m, every)
                lv = (((m(xv) - yv) ** 2).mean(-1) * mv).sum(-1) / mv.sum(-1)
                better = lv < best_loss
                best_loss = torch.where(better, lv, best_loss)
                for p, bp in zip(params, best):
                    bp[better] = p[better]
        if s == steps:
            break
        set_idx(m, rows)
        loss = masked_mse(m(x), y, msk)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if hold:
        with torch.no_grad():
            for p, bp in zip(params, best):
                p.copy_(bp)
    set_idx(m, every)
    return m


# ---- baselines that know the physical form (uniform grid = the prior) ----

def _grid(n_grid=100):
    om, ga = torch.meshgrid(torch.linspace(*OMEGA, n_grid), torch.linspace(*GAMMA, n_grid), indexing="ij")
    om, ga = om.flatten(), ga.flatten()
    return om, ga, transition(om, ga)


def _residual(ctx, Mg):
    n = ctx.shape[0]
    X, Y = ctx[:, :, :-1].reshape(n, -1, 2), ctx[:, :, 1:].reshape(n, -1, 2)
    XX, XY = X.transpose(1, 2) @ X, X.transpose(1, 2) @ Y
    return torch.einsum("gij,njk,gik->ng", Mg, XX, Mg) - 2 * torch.einsum("gij,nji->ng", Mg, XY)


def ls_rollout(ctx, s0, H=HORIZON):
    """Best-fitting (omega, gamma) on the grid, then simulate."""
    n, k = ctx.shape[:2]
    om, ga, Mg = _grid()
    if k == 0:
        om0, ga0 = torch.full((n,), sum(OMEGA) / 2), torch.full((n,), sum(GAMMA) / 2)
        return roll(transition(om0, ga0), s0, H)[:, 1:], om0, ga0
    best = _residual(ctx, Mg).argmin(1)
    return roll(Mg[best], s0, H)[:, 1:], om[best], ga[best]


def _loglik(ctx, Mg, noise):
    """Exact log-likelihood of the snippets under each grid system. A snippet stacks
    M^0 s, ..., M^{L-1} s with s ~ N(0, I), plus N(0, noise^2) noise, so it is a Gaussian
    vector with covariance G G^T + noise^2 I, G = [I; M; ...; M^{L-1}]. The context enters
    only through the (2L x 2L) second-moment matrix of the snippets."""
    n, k, L, _ = ctx.shape
    Mg = Mg.double()
    P = [torch.eye(2, dtype=torch.float64).expand(len(Mg), 2, 2)]
    for _ in range(L - 1):
        P.append(Mg @ P[-1])
    G = torch.cat(P, 1)
    C = G @ G.transpose(1, 2) + noise**2 * torch.eye(2 * L, dtype=torch.float64)
    y = ctx.double().reshape(n, k, 2 * L)
    Syy = torch.einsum("nki,nkj->nij", y, y)
    return -0.5 * torch.einsum("gij,nij->ng", torch.linalg.inv(C), Syy) - 0.5 * k * torch.linalg.slogdet(C)[1]


def posterior(ctx, noise=NOISE):
    """Exact grid posterior over (omega, gamma) under the uniform prior."""
    om, ga, Mg = _grid()
    n = ctx.shape[0]
    w = torch.softmax(_loglik(ctx, Mg, noise), 1).float() if ctx.shape[1] else torch.full((n, len(om)), 1 / len(om))
    return w, om, ga, Mg


def bayes_rollout(ctx, s0, H=HORIZON, noise=NOISE):
    """Posterior-mean forecast E[s_t | context, noisy s0]: average every grid system's
    rollout weighted by its posterior, started from E[s0 | noisy s0] = s0 / (1 + noise^2)."""
    w, om, ga, Mg = posterior(ctx, noise)
    P, Pt = [], torch.eye(2).expand(len(om), 2, 2)
    for _ in range(H):
        Pt = Mg @ Pt
        P.append(Pt)
    Pbar = torch.einsum("ng,gtij->ntij", w, torch.stack(P, 1))
    return torch.einsum("ntij,nj->nti", Pbar, s0 / (1 + noise**2)), w @ om, w @ ga


# ---- PINN: per-instance net x(t; x0, v0) with unknown omega, gamma ----

class BatchedPINN(nn.Module):
    def __init__(self, n, h=64, omega0=2.0, gamma0=0.275):
        super().__init__()
        def w(i, o):
            return nn.Parameter(torch.randn(n, i, o) / math.sqrt(i))
        self.W = nn.ParameterList([w(3, h), w(h, h), w(h, 1)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, o)) for o in (h, h, 1)])
        self.log_omega = nn.Parameter(torch.full((n,), math.log(omega0)))
        self.log_gamma = nn.Parameter(torch.full((n,), math.log(gamma0)))

    def forward(self, t, s0):
        z = torch.cat([t / (HORIZON * DT), s0], -1)
        for i in range(3):
            z = z @ self.W[i] + self.b[i]
            if i < 2:
                z = torch.tanh(z)
        return s0[..., :1] + s0[..., 1:] * t + t**2 * z

    def state(self, t, s0):
        t = t.requires_grad_(True)
        x = self(t, s0)
        v = torch.autograd.grad(x.sum(), t, create_graph=True)[0]
        return x, v, t


def fit_pinn(ctx, s0, H=HORIZON, steps=3000, lr=3e-3, n_col=128, w_phys=1.0, p_query=0.75, dev="cpu",
             identify=0.0, lr_theta=None, warmup=0.1):
    """identify > 0: fit theta with physics points at the snippet starts for that fraction of
    steps, then freeze it and put the physics points at the query start."""
    n, k, L, _ = ctx.shape
    ctx, s0 = ctx.to(dev), s0.to(dev)
    net = BatchedPINN(n).to(dev)
    theta = [net.log_omega, net.log_gamma]
    weights = [p for name, p in net.named_parameters() if not name.startswith("log_")]
    opt = torch.optim.Adam([dict(params=weights, lr=lr), dict(params=theta, lr=lr_theta or lr)])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 30)
    td = (torch.arange(1, L, device=dev) * DT).repeat(k)[None, :, None].expand(n, -1, 1)
    ic = ctx[:, :, :1].expand(-1, -1, L - 1, -1).reshape(n, -1, 2)
    obs = ctx[:, :, 1:].reshape(n, -1, 2)
    t_warm, t_id = int(warmup * steps), int(identify * steps) if k else 0
    two_phase = identify > 0

    def residual(tc, icc):
        x, xt, tc = net.state(tc, icc)
        xtt = torch.autograd.grad(xt.sum(), tc, create_graph=True)[0]
        om, ga = net.log_omega.exp()[:, None, None], net.log_gamma.exp()[:, None, None]
        return ((xtt + 2 * ga * xt + om**2 * x) ** 2).mean()

    for it in range(steps):
        learn_theta = k > 0 and (not two_phase or t_warm <= it < t_id)
        for p in theta:
            p.requires_grad_(learn_theta)
        loss = 0.0
        if k > 0:
            xd, vd, _ = net.state(td.clone(), ic)
            loss = ((torch.cat([xd, vd], -1) - obs) ** 2).mean()
        if not two_phase:
            tc = torch.rand(n, n_col, 1, device=dev) * H * DT
            icc = torch.where(torch.rand(n, n_col, 1, device=dev) < p_query,
                              s0[:, None].expand(-1, n_col, -1), torch.randn(n, n_col, 2, device=dev))
            loss = loss + w_phys * residual(tc, icc)
        elif it < t_id:
            if it >= t_warm:
                pick = torch.randint(0, k, (n, n_col, 1), device=dev).expand(-1, -1, 2)
                tc = torch.rand(n, n_col, 1, device=dev) * (L - 1) * DT
                loss = loss + w_phys * residual(tc, torch.gather(ctx[:, :, 0], 1, pick))
        else:
            tc = torch.rand(n, n_col, 1, device=dev) * H * DT
            loss = loss + w_phys * residual(tc, s0[:, None].expand(-1, n_col, -1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    tq = (torch.arange(1, H + 1, device=dev) * DT)[None, :, None].expand(n, -1, 1).clone()
    x, v, _ = net.state(tq, s0[:, None].expand(-1, H, -1))
    return torch.cat([x, v], -1).detach().cpu(), net.log_omega.exp().detach().cpu(), net.log_gamma.exp().detach().cpu()


# ---- training the ICL transformer ----

VAL_KS = (0, 2, 8, 16, K_MAX)


def evaluate(model, val, dev):
    model.eval()
    with torch.no_grad():
        out = [masked_mse(model(x.to(dev)), y.to(dev), m.to(dev)).item() for x, y, m in val]
    model.train()
    return out


def multistep_loss(model, ctx, q, R, dev):
    """MSE of an R-step rollout from the query start, with gradients through the fed-back predictions."""
    x, _, _ = tokens(ctx, q[:, :1])
    x, q, preds = x.to(dev), q.to(dev), []
    for _ in range(R):
        p = model(x)[:, -1]
        preds.append(p)
        x = torch.cat([x, F.pad(p, (0, 1))[:, None]], 1)
    return ((torch.stack(preds, 1) - q[:, 1:R + 1]) ** 2).mean()


def train(seed=0, steps=20_000, batch=64, lr=3e-4, d=128, layers=4, heads=4, every=200, out="ckpts",
          k_dist="uniform", ms_steps=0, ms_weight=1.0):
    torch.manual_seed(seed)
    dev = device()
    g = torch.Generator().manual_seed(seed)
    cfg = dict(d=d, layers=layers, heads=heads)
    model = ICLTransformer(**cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    val = []
    for k in VAL_KS:
        b = make_batch(256, k, g=torch.Generator().manual_seed(10_000 + k))
        val.append(tokens(b["ctx"], b["q_obs"]))
    kw = torch.arange(1, K_MAX + 2).float()
    hist, run = dict(step=[], train=[], val=[], val_k=[], val_ks=list(VAL_KS)), []
    t0 = time.time()
    for s in range(1, steps + 1):
        if k_dist == "uniform":
            k = int(torch.randint(0, K_MAX + 1, (1,), generator=g))
        else:
            k = int(torch.multinomial(kw, 1, generator=g))
        b = make_batch(batch, k, g=g)
        x, y, m = (t.to(dev) for t in tokens(b["ctx"], b["q_obs"]))
        loss = masked_mse(model(x), y, m)
        if ms_steps:
            loss = loss + ms_weight * multistep_loss(model, b["ctx"], b["q_obs"], ms_steps, dev)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append(loss.item())
        if s % every == 0:
            hist["step"].append(s)
            hist["train"].append(sum(run) / len(run))
            vk = evaluate(model, val, dev)
            hist["val_k"].append(vk)
            hist["val"].append(sum(vk) / len(vk))
            run = []
            print(f"{s:>6}  train {hist['train'][-1]:.4f}  val {hist['val'][-1]:.4f}  "
                  + " ".join(f"k{k}={v:.4f}" for k, v in zip(VAL_KS, vk)) + f"  {time.time() - t0:.0f}s", flush=True)
    os.makedirs(out, exist_ok=True)
    meta = dict(seconds=time.time() - t0, device=torch.cuda.get_device_name() if dev == "cuda" else dev,
                n_params=sum(p.numel() for p in model.parameters()), steps=steps, batch=batch, lr=lr,
                k_dist=k_dist, ms_steps=ms_steps, ms_weight=ms_weight, noise=NOISE)
    torch.save(dict(state=model.state_dict(), cfg=cfg, history=hist, seed=seed, meta=meta), f"{out}/icl_seed{seed}.pt")
    print(f"done in {meta['seconds']:.0f}s on {meta['device']}, {meta['n_params']} params")


def load(path):
    ck = torch.load(path, map_location="cpu")
    m = ICLTransformer(**ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.eval(), ck


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--out", default="ckpts")
    p.add_argument("--k_dist", default="uniform", choices=["uniform", "linear"], help="linear: P(k) ~ k + 1")
    p.add_argument("--ms_steps", type=int, default=0, help="steps in the multi-step loss (0 = off)")
    p.add_argument("--ms_weight", type=float, default=1.0)
    train(**vars(p.parse_args()))
