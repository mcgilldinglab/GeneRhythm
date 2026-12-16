"""Graph, training and latent embedding: one implementation for every model dataset.

Graph   PPI from HIPPIE (human, score >= 0.73) or MIPPIE (mouse, score >= 0.60) -> top-10 neighbours per gene -> D^-1/2 (A+I) D^-1/2
        (`core.graph.build_graph`, verbatim rt_unified.build_graph); edge weights = max(0, Pearson r) of the 10-point grid curves,
        alpha 1.0 (`core.graph.build_coexp_ppi_operator`, edge_mode 'pos_r').
Model   RawInputLightGCNVAE_R11: latent 4 / 6 / 1, hidden 40, beta_kl 5e-3, freq_decoder_mode frequency_only, loss sum_elbo_z10,
        use_ln_path, lightgcn. AdamW lr 5e-4, weight decay 0.01, batch 512, 600 epochs, seeds 11 ... 271.
Batches all profile x gene rows in shuffled order per epoch; for a single profile this
        is the Fig. 3 trainer (08_run_fig3_461_unit.py) step for step.
Latent  encoder means; "Zsc" = z-scored per dimension over all rows of the seed, before any downstream use.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .core.graph import build_graph, build_coexp_ppi_operator
from .core.features import SEEDS, compute_branch_vars
from .core.model import RawInputLightGCNVAE_R11, forward_batch_dense, encode_dense_gpu, RAW_NULLS

LAT = (4, 6, 1)
HPARAMS = dict(latent_dims=LAT, beta_kl=5e-3, hidden_dim=40, freq_decoder_mode='frequency_only', loss_type='sum_elbo_z10',
               use_ln_path=True, gcn_mode='lightgcn')
LR, WD, BATCH, EPOCHS = 5e-4, 0.01, 512, 600
PPI_THRESHOLD = {'human': 0.73, 'mouse': 0.60}          # per database (HIPPIE / MIPPIE score scales)


def ppi_graph(genes, species, ppi_files, aliases=None):
    """ppi_files = (interaction table, identifier mapping) of HIPPIE (human) or MIPPIE (mouse); aliases = symbols when genes are IDs."""
    return build_graph(genes, genes if aliases is None else aliases, species, PPI_THRESHOLD[species], ppi_files)


def operator(S_ppi, grid_curves):
    # alpha 1.0 = fixed default co-expression weighted PPI operator (GR_PPI_ALPHA override optional)
    import os
    return build_coexp_ppi_operator(S_ppi, grid_curves, edge_mode='pos_r', alpha=float(os.environ.get('GR_PPI_ALPHA', '1.0')))


def make_model(rel, bvars, device):
    return RawInputLightGCNVAE_R11(rel, branch_vars=bvars, **HPARAMS).to(device)


def train(inputs, S_ppi, out_dir, seeds=SEEDS, device=None):
    """inputs: dict from model_inputs.build (time / frequency / cell blocks: profiles x genes x width). Writes seed_<s>/{model.pth,
    native.npy, Training.json}; returns the list of seeds' native latents (profiles x genes x 11)."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    blocks = [np.asarray(inputs[k], np.float32) for k in ('time', 'frequency', 'cell')]
    n_prof, G = blocks[0].shape[:2]
    rel = inputs['reliability']
    M_w, g_stats = operator(S_ppi, inputs['curves'])
    M_dense = torch.from_numpy(M_w.toarray().astype(np.float32)).to(device)
    x_all = [np.concatenate([blocks[b][p] for p in range(n_prof)], axis=0).astype(np.float32) for b in range(3)]
    N = n_prof * G
    bvars = compute_branch_vars(x_all, rel)
    xt = [torch.from_numpy(v).to(device) for v in x_all]
    natives = []
    for seed in seeds:
        sd = Path(out_dir) / f'seed_{seed}'; sd.mkdir(parents=True, exist_ok=True)
        if (sd / 'native.npy').exists() and (sd / 'Training.json').exists():
            natives.append(np.load(sd / 'native.npy')); continue
        t0 = time.monotonic()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed); random.seed(seed)
        model = make_model(rel, bvars, device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        gen = torch.Generator(device=device).manual_seed(seed)
        final_loss = 0.0
        for _ in range(EPOCHS):
            model.train()
            order = torch.randperm(N, generator=gen, device=device)
            ep_loss = 0.0
            for st in range(0, N, BATCH):
                ix = order[st:st + BATCH]
                targets = [xt[b][ix] for b in range(3)]
                opt.zero_grad(set_to_none=True)
                preds, mus, lvs, _ = forward_batch_dense(model, xt, M_dense, n_prof, G, ix)
                loss, _ = model.compute_loss(preds, targets, mus, lvs)
                loss.backward(); opt.step()
                ep_loss += float(loss.detach()) * len(ix)
            final_loss = ep_loss / N
        assert np.isfinite(final_loss)
        model.eval()
        torch.save(model.state_dict(), sd / 'model.pth')
        native = np.stack([encode_dense_gpu(model, [blocks[b][p] for b in range(3)], M_dense, device)[0].cpu().numpy().astype(np.float64)
                           for p in range(n_prof)], axis=0)
        np.save(sd / 'native.npy', native)
        (sd / 'Training.json').write_text(json.dumps(dict(seed=seed, final_loss=final_loss, graph=g_stats, profiles=n_prof, genes=G,
                                                          seconds=round(time.monotonic() - t0, 1)), indent=1))
        natives.append(native)
    return natives


def load_models(inputs, S_ppi, model_dir, seeds=SEEDS, device=None):
    """Trained seeds with their Zsc centring / scaling (mean / SD of the seed's native latent over all rows)."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    blocks = [np.asarray(inputs[k], np.float32) for k in ('time', 'frequency', 'cell')]
    n_prof = blocks[0].shape[0]
    x_all = [np.concatenate([blocks[b][p] for p in range(n_prof)], axis=0) for b in range(3)]
    bvars = compute_branch_vars(x_all, inputs['reliability'])
    out = []
    for s in seeds:
        sd = Path(model_dir) / f'seed_{s}'
        m = make_model(inputs['reliability'], bvars, device)
        m.load_state_dict(torch.load(sd / 'model.pth', map_location=device, weights_only=True)); m.eval()
        nat = np.load(sd / 'native.npy').reshape(-1, sum(LAT))
        with torch.no_grad():
            h_ko_1 = [fenc(torch.full((1, dim), RAW_NULLS[b], dtype=torch.float32, device=device))[0]
                      for b, (fenc, dim) in enumerate(zip(m.feat_encoders(), m.block_dims))]
        out.append(dict(seed=s, model=m, mu_z_t=torch.from_numpy(nat.mean(0).astype(np.float32)).to(device),
                        cols_z_t=torch.from_numpy((1.0 / np.maximum(nat.std(0), 1e-8)).astype(np.float32)).to(device), h_ko_1=h_ko_1))
    return out


def zsc(native):
    """Per-dimension z-score of one seed's latent (08_run_fig3_461_unit.py)."""
    return (native - native.mean(axis=0, keepdims=True)) / np.maximum(native.std(axis=0, keepdims=True), 1e-8)
