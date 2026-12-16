"""PPI graph (HIPPIE / MIPPIE, top-10 neighbours, symmetric normalisation) and the co-expression-weighted operator.

Core reference implementation for GeneRhythm."""
import numpy as np
import pandas as pd
from scipy import sparse
from .features import build_gcn_operator


def build_graph(genes, aliases, species, thr, ppi_files):
    """Construct symmetric normalized k-NN PPI graph operator."""
    gi = {str(g): i for i, g in enumerate(aliases)}; dups = pd.Series(aliases).duplicated(keep=False).to_numpy(); gi = {g: i for g, i in gi.items() if not dups[i]}
    if species == 'mouse':
        pp, mapping = ppi_files
        info = pd.read_csv(mapping, sep='\t', dtype=str); emap = {r.entrez: gi[r.official_symbol] for r in info.itertuples() if r.official_symbol in gi}
        e = pd.read_csv(pp, sep='\t', usecols=['entrezA', 'entrezB', 'MIPPIE_score'], dtype={'entrezA': str, 'entrezB': str})
        pairs = zip(e.entrezA, e.entrezB, e.MIPPIE_score)
    else:
        pp, mapping = ppi_files
        info = pd.read_csv(mapping, sep='\t', dtype=str); emap = {r.entrez_id: gi[r.symbol] for r in info.itertuples() if r.symbol in gi and pd.notna(r.entrez_id)}
        e = pd.read_csv(pp, sep='\t', header=None, usecols=[1, 3, 4], dtype={1: str, 3: str}); pairs = zip(e[1], e[3], e[4])
    edges = {}
    for a, b, w in pairs:
        i, j = emap.get(a), emap.get(b); w = float(w)
        if i is None or j is None or i == j or w < thr:
            continue
        ij = tuple(sorted([i, j])); edges[ij] = max(w, edges.get(ij, 0))
    neighbours = [[] for _ in genes]
    for (i, j), w in edges.items():
        neighbours[i].append((j, w)); neighbours[j].append((i, w))
    kept = {}
    for i, nn in enumerate(neighbours):
        for j, w in sorted(nn, key=lambda v: (-v[1], v[0]))[:10]:
            kept[tuple(sorted([i, j]))] = w
    rr = list(range(len(genes))); cc = rr.copy(); ww = [1.] * len(genes)
    for (i, j), w in kept.items():
        rr.extend([i, j]); cc.extend([j, i]); ww.extend([w, w])
    adj = sparse.csr_matrix((ww, (rr, cc)), shape=(len(genes), len(genes))); degree = np.asarray(adj.sum(1)).ravel(); d = sparse.diags(1 / np.sqrt(degree))
    s = (d @ adj @ d).tocsr()
    return s, dict(edges=len(kept), connected_genes=int((degree > 1).sum()), isolates=int((degree == 1).sum()))


def build_coexp_ppi_operator(S_ppi, curves, edge_mode='pos_r', alpha=1.0):
    """Build fixed symmetric normalized co-expression weighted PPI operator M_w = (1-alpha)I + alpha S_w."""
    S_csr = S_ppi.tocsr()
    G = S_csr.shape[0]
    if edge_mode == 'unweighted':
        return build_gcn_operator(S_csr, alpha=alpha).tocsr(), dict(edge_mode='unweighted', off_edges=int((S_csr.nnz - G)), mean_w=1.0)

    X = np.concatenate([curves[p].astype(np.float64) for p in range(curves.shape[0])], axis=1)
    Xc = X - X.mean(axis=1, keepdims=True)
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)

    coo = S_csr.tocoo()
    off = coo.row != coo.col
    rows = coo.row[off]; cols = coo.col[off]
    r = (Xn[rows] * Xn[cols]).sum(axis=1)
    if edge_mode == 'pos_r':
        w = np.maximum(0.0, r)
    elif edge_mode == 'pos_r2':
        w = np.maximum(0.0, r) ** 2
    elif edge_mode == 'half_r':
        w = 0.5 * (1.0 + np.clip(r, -1.0, 1.0))
    else:
        raise ValueError(edge_mode)

    keep = w > 0.0
    W = sparse.coo_matrix((w[keep], (rows[keep], cols[keep])), shape=(G, G), dtype=np.float64).tocsr()
    # Ensure exact symmetry
    W = 0.5 * (W + W.T)
    W_hat = (W + sparse.identity(G, format='csr', dtype=np.float64)).tocsr()
    deg = np.asarray(W_hat.sum(axis=1)).ravel()
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_inv = sparse.diags(inv_sqrt, format='csr')
    S_w = (D_inv @ W_hat @ D_inv).tocsr()
    M_w = ((1.0 - float(alpha)) * sparse.identity(G, format='csr', dtype=np.float64) + float(alpha) * S_w).tocsr()
    stats_g = dict(
        edge_mode=edge_mode, alpha=float(alpha),
        raw_off_edges=int(off.sum()), kept_off_edges=int(keep.sum()),
        mean_w=round(float(w.mean()) if len(w) else 0.0, 4),
        mean_self_S=round(float(S_w.diagonal().mean()), 4),
    )
    return M_w, stats_g
