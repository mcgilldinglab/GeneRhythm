"""Model input blocks: FrozenUnifiedV3, cell-PCA basis, reliability, branch variances.

Core reference implementation for GeneRhythm."""
import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from sklearn.decomposition import TruncatedSVD
from .wavelet import raw_cwt as f3_raw_cwt, fit_reference as f3_fit_reference, transform as f3_transform, encode as f3_encode
from .wavelet import morlet_boundary_reliability


GRID = np.linspace(0.0, 1.0, 10)


PERIODS = np.geomspace(0.5, 1.0, 10)


LAT = (5, 5, 5)


SEEDS = [11, 17, 23, 31, 47, 71, 101, 131, 197, 271]


def reliability():
    rel, _ = morlet_boundary_reliability(GRID, PERIODS, 'cmor2.0-1.0', minimum_coverage=0.5)
    return rel.astype(np.float32)


def bin_means(X, cols, assign, n_bins):
    """Per-bin mean expression (G, n_bins)."""
    G = X.shape[1]
    means = np.zeros((G, n_bins), dtype=np.float64)
    is_sp = sparse.issparse(X)
    for b in range(n_bins):
        idx = cols[assign == b]
        assert len(idx) >= 5, f'bin {b} has {len(idx)} cells'
        sub = X[idx].toarray() if is_sp else X[idx]
        means[:, b] = sub.mean(axis=0)
    return means


def fit_cell_pca_basis(X, n_components=100, seed=0):
    """Fit 100 cell-axis orthonormal singular vectors U_scaled (N_cells, 100) from X (N_cells, G)."""
    N, G = X.shape
    k = min(n_components, min(N, G) - 1)
    svd = TruncatedSVD(n_components=k, random_state=seed)
    US = svd.fit_transform(X)
    svals = np.maximum(svd.singular_values_, 1e-12)
    U = US / svals[None, :]
    U_scaled = np.zeros((N, n_components), dtype=np.float64)
    U_scaled[:, :k] = U * np.sqrt(float(N))
    return U_scaled, svd.explained_variance_ratio_.astype(np.float64)


def group_cell_pca(X, cols, U_scaled):
    """Project each gene's expression across all cells in `cols` onto the 100-D cell-PCA basis -> (G, 100)."""
    sub_X = X[cols]
    sub_U = U_scaled[cols]
    if sparse.issparse(sub_X):
        E = np.asarray(sub_X.T @ sub_U, dtype=np.float64) / float(len(cols))
    else:
        E = (sub_X.T @ sub_U).astype(np.float64) / float(len(cols))
    return E


class FrozenUnifiedV3:
    """Unified forward-only feature extractor (v3):
      - Time (10):       RAW per-bin mean log1p expression directly (NO time_delta, NO normalization; knockout = 0.0).
      - Frequency (200): Forward-only cmor2.0-1.0 complex CWT (periods 0.5-1), 0.5 + 0.5*(Re, Im) (knockout = 0.5).
      - Cell (100):      Gene-across-all-cells 100-D PCA/SVD projection -> cross-profile frozen gene RMS + delta_c
                         -> global radial saturation (knockout = 0.5).
    """

    def fit(self, profiles):
        """profiles: list of (means (G, P), coords (P,), cell_pca_raw (G, 100))."""
        coefs, es = [], []
        for m, u, e in profiles:
            m = np.asarray(m, np.float64)
            u = np.asarray(u, np.float64)
            e = np.asarray(e, np.float64)
            coefs.append(f3_raw_cwt(m[None], u, GRID, PERIODS)[0])
            es.append(e)
        coefs = np.stack(coefs, axis=0)  # (n_prof, G, 10, 10)
        es = np.stack(es, axis=0)        # (n_prof, G, 100)

        # Branch 2 (Frequency)
        self.freq_ref, self.freq_bound = f3_fit_reference(coefs)

        # Branch 3 (Cell-PCA 100-D)
        gene_rms = np.sqrt(np.mean(es ** 2, axis=(0, 2)))  # (G,)
        self.delta_c = float(max(np.quantile(gene_rms, 0.25), 1e-6))
        self.cell_ref = gene_rms + self.delta_c
        u_c = es / self.cell_ref[None, :, None]
        self.cell_bound = float(max(np.quantile(np.abs(u_c), 0.99), 1e-6))
        return self

    def apply(self, m, u, e):
        m = np.asarray(m, np.float64)
        u = np.asarray(u, np.float64)
        e = np.asarray(e, np.float64)
        G = m.shape[0]
        # Branch 1: raw per-bin means directly (no time_delta, no normalization)
        if m.shape[1] == len(GRID):
            t = m
        else:
            t = np.maximum(PchipInterpolator(u, m, axis=1)(GRID), 0.0)
        # Branch 2: forward-only CWT
        f = f3_encode(f3_transform(f3_raw_cwt(m[None], u, GRID, PERIODS), self.freq_ref, self.freq_bound))[0].reshape(G, 200)
        # Branch 3: 100-D cell PCA
        uc = e / self.cell_ref[:, None]
        c = 0.5 + 0.5 * (uc / np.sqrt(self.cell_bound ** 2 + uc ** 2))
        return [t.astype(np.float32), f.astype(np.float32), c.astype(np.float32)]

    def state(self):
        return dict(
            freq_ref=self.freq_ref, freq_bound=self.freq_bound,
            cell_ref=self.cell_ref, cell_delta=np.array(self.delta_c, dtype=np.float64),
            cell_bound=np.array(self.cell_bound, dtype=np.float64),
        )

    @classmethod
    def load(cls, a):
        z = cls()
        z.freq_ref = a['freq_ref']; z.freq_bound = a['freq_bound']
        z.cell_ref = a['cell_ref']; z.delta_c = float(a['cell_delta']); z.cell_bound = float(a['cell_bound'])
        return z


def build_gcn_operator(S, alpha=0.5):
    """M = (1 - alpha) I + alpha S, where S = D^{-1/2}(A + I)D^{-1/2}."""
    S = sparse.csr_matrix(S, dtype=np.float64)
    G = S.shape[0]
    M = ((1.0 - float(alpha)) * sparse.identity(G, format='csr', dtype=np.float64) + float(alpha) * S).tocsr()
    return M


def compute_branch_vars(x_all, reliability_mask):
    """Exact variance of each branch across all training rows (weighted by reliability for branch 2)."""
    v1 = float(np.mean((x_all[0] - x_all[0].mean(axis=0, keepdims=True)) ** 2))
    rel_flat = np.broadcast_to(reliability_mask[None, :, :], (2, 10, 10)).reshape(1, 200).astype(np.float64)
    x2 = x_all[1].astype(np.float64)
    mu2 = x2.mean(axis=0, keepdims=True)
    v2 = float(np.mean(np.sum(((x2 - mu2) ** 2) * rel_flat, axis=1) / np.sum(rel_flat)))
    v3 = float(np.mean((x_all[2] - x_all[2].mean(axis=0, keepdims=True)) ** 2))
    return (max(v1, 1e-8), max(v2, 1e-8), max(v3, 1e-8))
