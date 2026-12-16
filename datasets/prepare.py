"""Download public datasets and build standardized AnnData (.h5ad) files for GeneRhythm.

Examples
--------
    python -m datasets.prepare --list
    python -m datasets.prepare --dataset ppi --download
    python -m datasets.prepare --dataset spatial_libd --download
    python -m datasets.prepare --dataset neural --download
    python -m datasets.prepare --dataset placenta --download
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import urllib.request
from pathlib import Path

from . import DATA

CATALOG = {
    'ppi': dict(
        accession='HIPPIE v2.3 / HGNC / MIPPIE v1.0',
        mode='direct-download',
        target='ppi/',
        urls={
            'hippie_v2_3.txt': 'http://cbdm-01.zdv.uni-mainz.de/~mschaefer/hippie/HIPPIE-current.mitab.txt',
            'hgnc_complete_set.txt': 'https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt',
            'mippie_ppi_v1_0.tsv': 'http://cbdm-01.zdv.uni-mainz.de/~galanisl/mippie/downloads/mippie_ppi_v1_0.tsv',
            'mippie_proteins_v1_0.tsv': 'http://cbdm-01.zdv.uni-mainz.de/~galanisl/mippie/downloads/mippie_proteins_v1_0.tsv',
        },
    ),
    'nasal': dict(
        accession='COVID-19 Cell Atlas (Lindeboom et al., Nature 2024)',
        mode='direct-h5ad',
        target='covid19_nasal/challenge_nasal.h5ad',
        portal='https://www.covid19cellatlas.org/ (download nasal challenge .h5ad directly)',
    ),
    't1d': dict(
        accession='ArrayExpress E-MTAB-15832 (Biradar et al., Genome Medicine 2025)',
        mode='direct-h5ad',
        target='t1d_cd4/E-MTAB-15832.h5ad',
        portal='https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-15832',
    ),
    'allen_covid': dict(
        accession='NCBI GEO GSE173590 (COVID-19) & GSE190992 (Healthy)',
        mode='raw-to-h5ad',
        target='covid19_monocytes/covid19_monocytes.h5ad',
        portal='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE173590 and GSE190992',
    ),
    'stephenson': dict(
        accession='ArrayExpress E-MTAB-10026 (Stephenson et al., Nature Medicine 2021)',
        mode='direct-h5ad',
        target='covid19_stephenson/covid_portal_210320_with_raw.h5ad',
        portal='https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-10026',
    ),
    'placenta': dict(
        accession='NCBI GEO GSE156125 (Jiang et al., Cell Discovery 2023)',
        mode='raw-to-h5ad',
        target='mouse_placenta/GSE156125_placenta.h5ad',
        portal='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE156125',
    ),
    'neural': dict(
        accession='NCBI GEO GSE119945 (MOCA Neural crest 2; Cao et al., Nature 2019)',
        mode='raw-to-h5ad',
        target='mouse_neural/GSE119945_neural_crest.h5ad',
        portal='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119945',
    ),
    't2d': dict(
        accession='NCBI GEO GSE129363 (Vijay et al., Nature Metabolism 2020)',
        mode='raw-to-h5ad',
        target='t2d_adipose/GSE129363_t2d.h5ad',
        portal='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE129363',
    ),
    'spatial_libd': dict(
        accession='LIBD Human DLPFC 10x Visium Section 151673 (Maynard et al., Nat Neurosci 2021)',
        mode='raw-to-h5ad',
        target='spatial_libd_151673/libd_151673.h5ad',
        urls={
            'filtered_feature_bc_matrix.h5': 'https://spatial-dlpfc.s3.us-east-2.amazonaws.com/h5/151673_filtered_feature_bc_matrix.h5',
            'tissue_positions_list.txt': 'https://raw.githubusercontent.com/LieberInstitute/HumanPilot/master/10X/151673/tissue_positions_list.txt',
            'tissue_hires_image.png': 'https://raw.githubusercontent.com/LieberInstitute/HumanPilot/master/10X/151673/tissue_hires_image.png',
            'scalefactors_json.json': 'https://raw.githubusercontent.com/LieberInstitute/HumanPilot/master/10X/151673/scalefactors_json.json',
        },
        portal='http://research.libd.org/spatialLIBD/',
    ),
    'arsenic': dict(
        accession='NCBI GEO GSE240753 (Makhani et al., 2025) + Ensembl GRCm38 GTF',
        mode='raw-to-h5ad',
        target='arsenic_multiome/arsenic_rna.h5ad & arsenic_atac.h5ad',
        portal='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE240753',
    ),
    'pdac': dict(
        accession='GSA PRJCA001063 (Peng et al., Cell Research 2019)',
        mode='direct-h5ad',
        target='pdac/PDAC_PRJCA001063.h5ad',
        portal='https://ngdc.cncb.ac.cn/gsa/browse/CRA001160 (PRJCA001063)',
    ),
    'pdac_bulk': dict(
        accession='8 PDAC bulk survival cohorts (TCGA-PAAD, E-MTAB-6134, GSE183795, CPTAC-3, GSE71729, ICGC-QCMG, GSE57495, GSE79668)',
        mode='raw-to-h5ad',
        target='pdac_bulk/<cohort>.h5ad',
        portal='https://www.cbioportal.org/ (paad_tcga, paad_cptac_2021, paad_qcmg_uq_2016), ArrayExpress E-MTAB-6134, NCBI GEO',
    ),
}


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f'[skip] already exists: {dest}')
        return dest
    print(f'[download] {url} -> {dest}')
    req = urllib.request.Request(url, headers={'User-Agent': 'GeneRhythm-DataPrep/2.6'})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, 'wb') as fh:
        shutil.copyfileobj(resp, fh)
    return dest


def prepare_ppi(download: bool = True) -> None:
    out = DATA / 'ppi'
    out.mkdir(parents=True, exist_ok=True)
    for fname, url in CATALOG['ppi']['urls'].items():
        if download:
            _download(url, out / fname)
        else:
            print(f'  {fname}: {url}')


def prepare_neural(raw_dir: Path | None = None) -> Path:
    """Convert raw GSE119945 (MOCA) MatrixMarket counts + annotations into Neural crest 2 .h5ad."""
    import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
    raw = raw_dir or (DATA / 'mouse_neural/raw')
    out_h5ad = DATA / 'mouse_neural/GSE119945_neural_crest.h5ad'
    ca = pd.read_csv(raw / 'MOCA_cell_annotate.csv', low_memory=False)
    ga = pd.read_csv(raw / 'GSE119945_gene_annotate.csv.gz')
    gid = ga.gene_id.astype(str).str.replace(r'\..*$', '', regex=True).to_numpy()
    sym = ga.gene_short_name.astype(str).to_numpy()
    mask = (
        ca.Main_trajectory.eq('Neural crest 2')
        & ca.detected_doublet.astype(str).eq('False')
        & ca.doublet_cluster.astype(str).eq('False')
        & ca.Sub_trajectory_name.notna()
    )
    ix = np.flatnonzero(mask.to_numpy())
    cell_to = np.full(len(ca), -1, np.int64)
    cell_to[ix] = np.arange(len(ix))
    parts = []
    with gzip.open(raw / 'GSE119945_gene_count.txt.gz', 'rt') as fh:
        assert fh.readline().startswith('%%MatrixMarket')
        fh.readline()
    for ch in pd.read_csv(
        raw / 'GSE119945_gene_count.txt.gz', sep=' ', header=None, skiprows=2,
        names=['g', 'c', 'v'], dtype={'g': np.int64, 'c': np.int64, 'v': np.float64}, chunksize=50_000_000
    ):
        r = cell_to[ch.c.to_numpy() - 1]
        k = r >= 0
        if k.any():
            parts.append((r[k], ch.g.to_numpy()[k] - 1, ch.v.to_numpy()[k]))
    X = sp.csr_matrix(
        (np.concatenate([p[2] for p in parts]), (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))),
        shape=(len(ix), len(gid)), dtype=np.float32,
    )
    meta = ca.iloc[ix].reset_index(drop=True)
    obs = pd.DataFrame({'donor': ('E' + meta.embryo_id.astype(int).astype(str)).to_numpy(), 'group': 'case'}, index=meta['sample'].astype(str).to_numpy())
    var = pd.DataFrame({'gene_symbol': sym}, index=gid)
    adata = ad.AnnData(X=X, obs=obs, var=var)
    out_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_h5ad)
    print(f'[ok] wrote {out_h5ad} ({adata.shape})')
    return out_h5ad


def prepare_placenta(raw_dir: Path | None = None) -> Path:
    """Convert raw GSE156125 MTR15682 CSV matrix + metadata into standardized .h5ad."""
    import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
    raw = raw_dir or (DATA / 'mouse_placenta/raw')
    out_h5ad = DATA / 'mouse_placenta/GSE156125_placenta.h5ad'
    meta = pd.read_csv(raw / 'MTR15682-meta.csv', index_col=0)
    genes, blocks, cols = [], [], None
    for ch in pd.read_csv(raw / 'MTR15682-matrix.csv', index_col=0, chunksize=1000):
        cols = ch.columns if cols is None else cols
        genes.append(ch.index.astype(str).to_numpy())
        blocks.append(sp.csr_matrix(ch.to_numpy(np.float32)))
    X = sp.vstack(blocks, format='csr').T.tocsr()
    meta = meta.loc[cols]
    t = meta.stage.astype(str).str.replace('E', '', regex=False).astype(float).to_numpy()
    obs = pd.DataFrame({'donor': 'placenta', 'group': 'case', 'time': t}, index=cols.astype(str))
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=np.concatenate(genes)))
    out_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_h5ad)
    print(f'[ok] wrote {out_h5ad} ({adata.shape})')
    return out_h5ad


def prepare_spatial_libd(download: bool = False, raw_dir: Path | None = None) -> Path:
    """Download and package LIBD DLPFC section 151673 into a self-contained .h5ad."""
    import pandas as pd, scanpy as sc
    raw = raw_dir or (DATA / 'spatial_libd_151673/raw')
    out_h5ad = DATA / 'spatial_libd_151673/libd_151673.h5ad'
    if download:
        for fname, url in CATALOG['spatial_libd']['urls'].items():
            _download(url, raw / fname)
    a = sc.read_10x_h5(str(raw / 'filtered_feature_bc_matrix.h5'))
    a.var_names_make_unique()
    pos = pd.read_csv(raw / 'tissue_positions_list.txt', header=None, index_col=0)
    xy = pos.loc[a.obs_names].iloc[:, -2:].to_numpy(float)
    a.obs['x'] = xy[:, 0]
    a.obs['y'] = xy[:, 1]
    if (raw / 'layer_guess_151673.csv').exists():
        lab = pd.read_csv(raw / 'layer_guess_151673.csv').set_index('spot_name')
        lab = lab[~lab.index.duplicated()]
        a.obs['layer'] = lab.layer.astype(str).str.replace(' ', '', regex=False).reindex(a.obs_names).fillna('nan').to_numpy()
    a.uns['paths'] = {
        'Cross': {'start': [9392.0, 4687.0], 'end': [3351.7, 4687.0]},
        'Intra': {'start': [9392.0, 4687.0], 'end': [9392.0, 6064.8]},
    }
    if (raw / 'tissue_hires_image.png').exists() and (raw / 'scalefactors_json.json').exists():
        import numpy as np
        from PIL import Image
        sf = json.loads((raw / 'scalefactors_json.json').read_text())
        a.uns['spatial'] = {
            '151673': {
                'images': {'hires': np.asarray(Image.open(raw / 'tissue_hires_image.png').convert('RGB'))},
                'scalefactors': sf,
            }
        }
    out_h5ad.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(out_h5ad)
    print(f'[ok] wrote {out_h5ad} ({a.shape})')
    return out_h5ad


def prepare_arsenic(raw_dir: Path | None = None) -> tuple[Path, Path]:
    """Convert raw GSE240753 10x Multiome (Arsenic/Control matrix.mtx) into paired RNA & ATAC .h5ad."""
    import anndata as ad, numpy as np, pandas as pd, scipy.io as sio, scipy.sparse as sp
    raw = raw_dir or (DATA / 'arsenic_multiome/raw')
    out_dir = DATA / 'arsenic_multiome'
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {'Arsenic': 'case', 'Control': 'control'}

    def _read_folder(folder: str):
        m = sio.mmread(str(raw / folder / 'matrix.mtx')).tocsr()
        f = pd.read_csv(raw / folder / 'features.tsv', sep='\t', header=None, names=['id', 'name', 'type', 'chr', 'start', 'end'])
        b = pd.read_csv(raw / folder / 'barcodes.tsv', sep='\t', header=None)[0].astype(str).to_numpy()
        return m, f, b

    def _match_peaks(fa: pd.DataFrame, fb: pd.DataFrame):
        pairs = []
        for ch in sorted(set(fa.chr) & set(fb.chr)):
            a, b = fa[fa.chr == ch].sort_values('start'), fb[fb.chr == ch].sort_values('start')
            bs, be, bi = b.start.to_numpy(), b.end.to_numpy(), b.index.to_numpy()
            best_a = {}
            for ia, s, e in zip(a.index, a.start, a.end):
                lo, hi = np.searchsorted(be, s, side='right'), np.searchsorted(bs, e, side='left')
                if hi > lo:
                    ov = np.minimum(be[lo:hi], e) - np.maximum(bs[lo:hi], s)
                    k = int(np.argmax(ov))
                    if ov[k] > 0:
                        best_a[ia] = (int(bi[lo + k]), int(ov[k]))
            by_b = {}
            for ia, (ib, ov) in best_a.items():
                if ib not in by_b or ov > by_b[ib][1]:
                    by_b[ib] = (ia, ov)
            for ib, (ia, _) in by_b.items():
                pairs.append((ia, ib, f'{ch}:{min(int(fa.loc[ia, "start"]), int(fb.loc[ib, "start"]))}-{max(int(fa.loc[ia, "end"]), int(fb.loc[ib, "end"]))}'))
        return pairs

    loaded = {g: _read_folder(g) for g in groups}
    gex = [np.flatnonzero(loaded[g][1].type == 'Gene Expression') for g in groups]
    pk = [loaded[g][1][loaded[g][1].type == 'Peaks'].copy() for g in groups]
    for p in pk:
        p['start'] = p.start.astype(int)
        p['end'] = p.end.astype(int)
    pairs = _match_peaks(pk[0], pk[1])
    ia = np.array([p[0] for p in pairs])
    ib = np.array([p[1] for p in pairs])
    pnames = np.array([p[2] for p in pairs])
    xr = sp.vstack([loaded['Arsenic'][0][gex[0]].T, loaded['Control'][0][gex[1]].T], format='csr').astype(np.float32)
    xa = sp.vstack([loaded['Arsenic'][0][ia].T, loaded['Control'][0][ib].T], format='csr').astype(np.float32)
    obs = pd.DataFrame(
        {
            'group': ['case'] * len(loaded['Arsenic'][2]) + ['control'] * len(loaded['Control'][2]),
            'donor': ['Arsenic'] * len(loaded['Arsenic'][2]) + ['Control'] * len(loaded['Control'][2]),
        },
        index=[f'ars_{c}' for c in loaded['Arsenic'][2]] + [f'ctrl_{c}' for c in loaded['Control'][2]],
    )
    rna_path = out_dir / 'arsenic_rna.h5ad'
    atac_path = out_dir / 'arsenic_atac.h5ad'
    ad.AnnData(X=xr, obs=obs, var=pd.DataFrame(index=loaded['Arsenic'][1].name.to_numpy()[gex[0]])).write_h5ad(rna_path)
    ad.AnnData(X=xa, obs=obs, var=pd.DataFrame(index=pnames)).write_h5ad(atac_path)
    print(f'[ok] wrote {rna_path} ({xr.shape}) and {atac_path} ({xa.shape})')
    return rna_path, atac_path


def list_catalog() -> None:
    print(f'GENERHYTHM_DATA = {DATA}\n')
    for name, info in CATALOG.items():
        print(f'[{name}] ({info["mode"]})')
        print(f'  Accession : {info["accession"]}')
        print(f'  Target    : {DATA / info["target"]}')
        if 'portal' in info:
            print(f'  Portal    : {info["portal"]}')
        if 'urls' in info:
            for fn, u in info['urls'].items():
                print(f'  Direct URL: {fn} -> {u}')
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description='Download public datasets and build standardized .h5ad files.')
    ap.add_argument('--list', action='store_true', help='List all datasets, accessions, URLs, and target .h5ad paths.')
    ap.add_argument('--dataset', choices=sorted(CATALOG), help='Dataset key to download/prepare.')
    ap.add_argument('--download', action='store_true', help='Download directly accessible files where URLs are provided.')
    ap.add_argument('--raw-dir', type=Path, default=None, help='Optional custom directory containing downloaded raw files.')
    args = ap.parse_args()

    if args.list or not args.dataset:
        list_catalog()
        return

    if args.dataset == 'ppi':
        prepare_ppi(download=args.download)
    elif args.dataset == 'neural':
        prepare_neural(raw_dir=args.raw_dir)
    elif args.dataset == 'placenta':
        prepare_placenta(raw_dir=args.raw_dir)
    elif args.dataset == 'spatial_libd':
        prepare_spatial_libd(download=args.download, raw_dir=args.raw_dir)
    elif args.dataset == 'arsenic':
        prepare_arsenic(raw_dir=args.raw_dir)
    else:
        info = CATALOG[args.dataset]
        print(f"[{args.dataset}] Download from: {info.get('portal', info['accession'])}")
        print(f"Place prepared file(s) at: {DATA / info['target']}")


if __name__ == '__main__':
    main()
