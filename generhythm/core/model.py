"""RawInputLightGCNVAE_R11 and the layers / helpers it uses.

Core reference implementation for GeneRhythm."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from .features import LAT


class ComplexConv2d(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.real = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.imag = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        with torch.no_grad():
            self.real.weight.div_(np.sqrt(2.))
            self.imag.weight.div_(np.sqrt(2.))

    def forward(self, z):
        return torch.complex(self.real(z.real) - self.imag(z.imag),
                             self.real(z.imag) + self.imag(z.real))

    def real_control(self):
        a, b = self.real.weight, self.imag.weight
        control = nn.Conv2d(2 * a.shape[1], 2 * a.shape[0], 3, padding=1, bias=False)
        with torch.no_grad():
            control.weight.copy_(torch.cat((torch.cat((a, -b), dim=1),
                                           torch.cat((b, a), dim=1)), dim=0))
        return control


class RadialGate(nn.Module):
    """Smooth bounded amplitude gate; retain phase and avoid division by |z|."""
    def __init__(self, channels):
        super().__init__()
        self.slope = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, z):
        return z * torch.sigmoid(self.slope * z.abs() + self.bias)


class RawAndShapeTimeEncoder(nn.Module):
    """Takes RAW unnormalized 10-bin mean log1p expression x1 (B, 10).
    Inside the network, concatenates [x1, LayerNorm(x1; eps)] so the encoder sees BOTH raw amplitude
    and scale-free temporal trajectory shape. Exact knockout x1=0 -> x1_ln=0."""

    def __init__(self, in_dim=10, hidden_dim=40, ln_eps=1e-5, use_ln_path=True):
        super().__init__()
        self.ln_eps = float(ln_eps)
        self.use_ln_path = bool(use_ln_path)
        eff_in = 2 * in_dim if self.use_ln_path else in_dim
        self.net = nn.Sequential(
            nn.Linear(eff_in, 70), nn.LeakyReLU(),
            nn.Linear(70, hidden_dim), nn.LeakyReLU(),
        )

    def forward(self, x):
        if self.use_ln_path:
            xc = x - x.mean(dim=-1, keepdim=True)
            xln = xc / torch.sqrt(xc.square().mean(dim=-1, keepdim=True) + self.ln_eps)
            x = torch.cat([x, xln], dim=-1)
        return self.net(x)


class ComplexFrequencyConvFeatures(nn.Module):
    """Exact phase-equivariant ComplexConv2d + RadialGate outputting 400-D (no 40-D bottleneck before LightGCN!)."""

    def __init__(self, grid_shape, reliability_mask, channels=4):
        super().__init__()
        self.grid_shape = tuple(map(int, grid_shape))
        self.complex_channels = int(channels) // 2
        self.out_dim = int(channels) * int(np.prod(self.grid_shape))
        mask = torch.as_tensor(reliability_mask, dtype=torch.float32)
        self.register_buffer('reliability', mask[None, None])
        seed = torch.initial_seed()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 2718)
            self.convolutions = nn.ModuleList([
                ComplexConv2d(1, self.complex_channels),
                ComplexConv2d(self.complex_channels, self.complex_channels),
            ])
            self.gates = nn.ModuleList([RadialGate(self.complex_channels) for _ in range(2)])

    def forward(self, x):
        vals = 2.0 * x.reshape(-1, 2, *self.grid_shape) - 1.0
        z = torch.complex(vals[:, :1], vals[:, 1:]) * self.reliability
        for conv, gate in zip(self.convolutions, self.gates):
            z = gate(conv(z))
        return torch.cat((z.real, z.imag), dim=1).flatten(1)


class PureLightGCNHead(nn.Module):
    """True LightGCN (He et al. 2020): linear propagation M @ h directly into variational posterior (mu, log_var),
    or optional residual MLP ('residual')."""

    def __init__(self, in_dim, latent_dim, mode='lightgcn'):
        super().__init__()
        self.mode = str(mode)
        self.latent_dim = int(latent_dim)
        if self.mode == 'residual':
            self.gcn_lin = nn.Linear(in_dim, in_dim)
            self.act = nn.LeakyReLU()
        else:
            self.gcn_lin = None
        self.post = nn.Linear(in_dim, 2 * latent_dim)

    def from_propagated(self, mh):
        u = mh if self.gcn_lin is None else (mh + self.act(self.gcn_lin(mh)))
        out = self.post(u)
        mu = out[:, :self.latent_dim]
        lv = out[:, self.latent_dim:].clamp(-12.0, 8.0)
        return mu, lv


def forward_batch_dense(model, x_all_t, M_dense, n_prof, G, row_idx=None):
    mus, lvs, zs = [], [], []
    for fenc, ghead, xb in zip(model.feat_encoders(), model.gcn_heads(), x_all_t):
        h = fenc(xb)
        H = h.shape[1]
        mh = torch.matmul(M_dense, h.view(n_prof, G, H)).reshape(n_prof * G, H)
        if row_idx is not None:
            mh = mh[row_idx]
        mu, lv = ghead.from_propagated(mh)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        mus.append(mu); lvs.append(lv); zs.append(z)
    z_all = torch.cat(zs, dim=1)
    preds = model.decode(z_all)
    return preds, mus, lvs, z_all


def encode_dense_gpu(model, blocks_np, M_dense, device):
    model.eval()
    mus, hs, mhs = [], [], []
    with torch.no_grad():
        for fenc, ghead, xb in zip(model.feat_encoders(), model.gcn_heads(), blocks_np):
            xt = torch.from_numpy(np.asarray(xb, np.float32)).to(device)
            h = fenc(xt)
            mh = torch.matmul(M_dense, h)
            mu, _ = ghead.from_propagated(mh)
            mus.append(mu); hs.append(h); mhs.append(mh)
    return torch.cat(mus, dim=1), hs, mhs


def canonical(labels):
    return np.array([f'c{i:04d}' for i in pd.factorize(np.asarray(labels).astype(str), sort=False)[0]])


RAW_NULLS = (0.0, 0.5, 0.0)


def invert_cell_raw(c, b, ref):
    """Exact algebraic inverse of c = 0.5 + 0.5 * u / sqrt(b^2 + u^2), u = E / ref.
    Maps null c=0.5 -> exact E=0.0."""
    c64 = np.asarray(c, dtype=np.float64)
    y = np.clip(2.0 * c64 - 1.0, -0.9999999, 0.9999999)
    u = float(b) * y / np.sqrt(1.0 - y * y)
    ref64 = np.asarray(ref, dtype=np.float64)
    if u.ndim == 3:
        E = u * ref64[None, :, None]
    else:
        E = u * ref64[:, None]
    return E.astype(np.float32)


class RawInputLightGCNVAE(nn.Module):
    """Pure raw-input (raw Time + CWT Freq + raw Cell-PCA), zero-arbitrary-weight LightGCN-VAE."""

    def __init__(self, reliability_mask, latent_dims=LAT, beta_kl=5e-4, hidden_dim=40,
                 freq_decoder_mode='frequency_only', loss_type='sum_elbo_corr',
                 use_ln_path=True, gcn_mode='lightgcn', branch_vars=(1.0, 1.0, 1.0)):
        super().__init__()
        self.block_dims = (10, 200, 100)
        self.latent_dims = tuple(latent_dims)
        self.total_latent_dim = sum(self.latent_dims)
        self.beta_kl = float(beta_kl)
        self.freq_decoder_mode = str(freq_decoder_mode)
        self.loss_type = str(loss_type)

        self.feat1 = RawAndShapeTimeEncoder(10, hidden_dim, ln_eps=1e-5, use_ln_path=use_ln_path)
        self.feat2 = ComplexFrequencyConvFeatures((10, 10), reliability_mask, channels=4)
        self.feat3 = nn.Sequential(
            nn.Linear(self.block_dims[2], 70), nn.LeakyReLU(),
            nn.Linear(70, hidden_dim), nn.LeakyReLU(),
        )

        self.gcn1 = PureLightGCNHead(hidden_dim, self.latent_dims[0], mode=gcn_mode)
        self.gcn2 = PureLightGCNHead(self.feat2.out_dim, self.latent_dims[1], mode='lightgcn')
        self.gcn3 = PureLightGCNHead(hidden_dim, self.latent_dims[2], mode=gcn_mode)

        # Linear output on BOTH decoder1 (raw log1p Time) and decoder3 (raw signed Cell-PCA)
        self.decoder_forward1 = nn.Sequential(
            nn.Linear(self.total_latent_dim, 40), nn.LeakyReLU(),
            nn.Linear(40, 70), nn.LeakyReLU(),
            nn.Linear(70, self.block_dims[0]),
        )
        self.decoder_forward2 = nn.Sequential(
            nn.Linear(self.total_latent_dim, 30), nn.LeakyReLU(),
            nn.Linear(30, 40), nn.LeakyReLU(),
            nn.Linear(40, self.block_dims[1]), nn.Sigmoid(),
        )
        self.decoder_forward3 = nn.Sequential(
            nn.Linear(self.total_latent_dim, 40), nn.LeakyReLU(),
            nn.Linear(40, 70), nn.LeakyReLU(),
            nn.Linear(70, self.block_dims[2]),
        )

        rel = torch.as_tensor(reliability_mask, dtype=torch.float32)
        rel_flat = rel.expand(2, 10, 10).reshape(1, 200)
        self.register_buffer('freq_rel_weight', rel_flat)
        self.register_buffer('freq_rel_sum', rel_flat.sum())
        bv = torch.tensor([max(float(v), 1e-8) for v in branch_vars], dtype=torch.float32)
        self.register_buffer('branch_vars', bv)

    def feat_encoders(self):
        return (self.feat1, self.feat2, self.feat3)

    def gcn_heads(self):
        return (self.gcn1, self.gcn2, self.gcn3)

    def decode(self, z_all):
        if self.freq_decoder_mode == 'frequency_only':
            s0, s1 = self.latent_dims[0], self.latent_dims[0] + self.latent_dims[1]
            z_f = torch.cat([torch.zeros_like(z_all[:, :s0]), z_all[:, s0:s1], torch.zeros_like(z_all[:, s1:])], dim=1)
        else:
            z_f = z_all
        return [
            self.decoder_forward1(z_all),
            self.decoder_forward2(z_f),
            self.decoder_forward3(z_all),
        ]

    def _pearson_shape_loss(self, pred, targ):
        p_c = pred - pred.mean(dim=1, keepdim=True)
        t_c = targ - targ.mean(dim=1, keepdim=True)
        t_var = t_c.square().mean(dim=1)
        r = (p_c * t_c).mean(dim=1) / torch.sqrt((p_c.square().mean(dim=1) + 1e-8) * (t_var + 1e-8))
        mask = (t_var > 1e-12).to(pred.dtype)
        return ((1.0 - r) * mask).sum() / mask.sum().clamp_min(1.0)

    def compute_loss(self, preds, targets, mus, lvs):
        se1 = (preds[0] - targets[0]).square()
        se2 = (preds[1] - targets[1]).square() * self.freq_rel_weight
        se3 = (preds[2] - targets[2]).square()
        mse1 = se1.mean()
        wmse2 = se2.sum(dim=1).mean() / self.freq_rel_sum
        mse3 = se3.mean()
        kl = sum((-0.5 * (1.0 + lv - mu.square() - lv.exp()).sum(dim=1)).mean() for mu, lv in zip(mus, lvs))

        if self.loss_type == 'sum_elbo':
            l1 = se1.sum(dim=1).mean()
            l2 = se2.sum(dim=1).mean()
            l3 = se3.sum(dim=1).mean()
            loss = l1 + l2 + l3 + self.beta_kl * kl
            comp = (float(l1.detach()), float(l2.detach()), float(l3.detach()), float(kl.detach()))
        elif self.loss_type == 'sum_elbo_corr':
            l1 = se1.sum(dim=1).mean()
            sh1 = self._pearson_shape_loss(preds[0], targets[0])
            l2 = se2.sum(dim=1).mean()
            l3 = se3.sum(dim=1).mean()
            loss = l1 + sh1 + l2 + l3 + self.beta_kl * kl
            comp = (float(l1.detach()), float(sh1.detach()), float(l2.detach()), float(l3.detach()), float(kl.detach()))
        elif self.loss_type == 'sum_elbo_z10':
            # 10-D z-scored temporal MSE (exact 10-element sum of standardized curve error!) + raw sum_elbo
            p_c = preds[0] - preds[0].mean(dim=1, keepdim=True)
            t_c = targets[0] - targets[0].mean(dim=1, keepdim=True)
            t_sd = torch.sqrt(t_c.square().mean(dim=1, keepdim=True) + 1e-8)
            p_sd = torch.sqrt(p_c.square().mean(dim=1, keepdim=True) + 1e-8)
            mask = (t_c.square().mean(dim=1) > 1e-12).to(preds[0].dtype)
            z10 = (((p_c / p_sd) - (t_c / t_sd)).square().sum(dim=1) * mask).sum() / mask.sum().clamp_min(1.0)
            l1 = se1.sum(dim=1).mean()
            l2 = se2.sum(dim=1).mean()
            l3 = se3.sum(dim=1).mean()
            loss = l1 + z10 + l2 + l3 + self.beta_kl * kl
            comp = (float(l1.detach()), float(z10.detach()), float(l2.detach()), float(l3.detach()), float(kl.detach()))
        elif self.loss_type == 'var_norm_corr':
            l1 = 0.5 * (mse1 / self.branch_vars[0]) + 0.5 * self._pearson_shape_loss(preds[0], targets[0])
            l2 = wmse2 / self.branch_vars[1]
            l3 = mse3 / self.branch_vars[2]
            loss = l1 + l2 + l3 + self.beta_kl * kl
            comp = (float(l1.detach()), float(l2.detach()), float(l3.detach()), float(kl.detach()))
        else:
            raise ValueError(self.loss_type)
        return loss, comp


class RawInputLightGCNVAE_R11(RawInputLightGCNVAE):
    """Extends RawInputLightGCNVAE with textbook sum_elbo_zmean = l1 + mean_10((z_hat-z)^2) + l2 + l3."""

    def compute_loss(self, preds, targets, mus, lvs):
        if self.loss_type != 'sum_elbo_zmean':
            return super().compute_loss(preds, targets, mus, lvs)
        se1 = (preds[0] - targets[0]).square()
        se2 = (preds[1] - targets[1]).square() * self.freq_rel_weight
        se3 = (preds[2] - targets[2]).square()
        kl = sum((-0.5 * (1.0 + lv - mu.square() - lv.exp()).sum(dim=1)).mean() for mu, lv in zip(mus, lvs))
        p_c = preds[0] - preds[0].mean(dim=1, keepdim=True)
        t_c = targets[0] - targets[0].mean(dim=1, keepdim=True)
        t_sd = torch.sqrt(t_c.square().mean(dim=1, keepdim=True) + 1e-8)
        p_sd = torch.sqrt(p_c.square().mean(dim=1, keepdim=True) + 1e-8)
        mask = (t_c.square().mean(dim=1) > 1e-12).to(preds[0].dtype)
        zm = (((p_c / p_sd) - (t_c / t_sd)).square().mean(dim=1) * mask).sum() / mask.sum().clamp_min(1.0)
        l1 = se1.sum(dim=1).mean()
        l2 = se2.sum(dim=1).mean()
        l3 = se3.sum(dim=1).mean()
        loss = l1 + zm + l2 + l3 + self.beta_kl * kl
        return loss, (float(l1.detach()), float(zm.detach()), float(l2.detach()), float(l3.detach()), float(kl.detach()))


def branch_rms_stats_lat(native, lat):
    n_prof, G, _ = native.shape
    pooled, within = [], []
    s = 0
    for k in lat:
        e = s + k
        v = native[:, :, s:e]
        p_mean = v.mean(axis=(0, 1), keepdims=True)
        pooled.append(float(np.sqrt(np.mean(np.sum((v - p_mean) ** 2, axis=-1)))))
        if n_prof >= 2:
            g_mean = v.mean(axis=0, keepdims=True)
            within.append(float(np.sqrt(np.mean(np.sum((v - g_mean) ** 2, axis=-1)))))
        else:
            within.append(pooled[-1])
        s = e
    return np.asarray(pooled, float), np.asarray(within, float)


def standardize_latent_branches_lat(z, scales, lat):
    cols = np.concatenate([np.repeat(np.sqrt(1.0 / 3.0) / max(c, 1e-8), k) for c, k in zip(scales, lat)])
    return z * cols
