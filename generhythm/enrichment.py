"""Enrichment and peak -> gene links (spec rows "Enrichment" and "Primed genes").

g:Profiler g:GOSt, GO:BP/MF/CC, KEGG, REAC, WP, every term, domain_scope 'annotated', significance_threshold_method 'fdr', FDR < 0.05
(request body and parsing of 03_fetch_enrichments_keepribo.py; needs internet: run on a login node). Query = frequency-only features;
for peaks the linked genes (`link50`). `enrichr_disgenet` adds the DisGeNET disease terms of Fig. 6 (request of
03_fetch_enrichments_keepribo.py / fetch_fig6_enrich.py, vendored here 2026-12-15 so every manuscript result comes from the package).
Never send personal data in the request; the User-Agent is a generic client name.
"""
import json
import urllib.request

import numpy as np
import pandas as pd

URL = 'https://biit.cs.ut.ee/gprofiler/api/gost/profile/'
ENRICHR_ADD, ENRICHR_ENRICH = 'https://maayanlab.cloud/Enrichr/addList', 'https://maayanlab.cloud/Enrichr/enrich'
BODY = dict(sources=['GO:BP', 'GO:MF', 'GO:CC', 'KEGG', 'REAC', 'WP'], user_threshold=0.05, significance_threshold_method='fdr',
            domain_scope='annotated', no_evidences=False)
PROMOTER_BP, LINK_MAX_BP = 2000, 50000


def gprofiler(query, organism, return_raw=False):
    """FDR-significant terms of the query. return_raw also gives the whole g:Profiler answer (`result` list, `meta.version`)."""
    body = dict(organism=organism, query=list(query), **BODY)
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'User-Agent': 'python-gost-client'})
    out = json.loads(urllib.request.urlopen(req, timeout=180).read())
    gm = out['meta']['genes_metadata']['query']['query_1']
    ensgs = gm['ensgs']; e2n = {}
    for nm, ids in gm['mapping'].items():
        for i in ids: e2n.setdefault(i, nm)
    rows = []
    for x in out['result']:
        ev = x.get('intersections') or []
        rows.append(dict(source=x['source'], term=x['name'], native=x['native'], fdr=float(x['p_value']),
                         overlap=int(x['intersection_size']), term_size=int(x['term_size']), query_size=int(x['query_size']),
                         genes=';'.join(e2n.get(ensgs[i], ensgs[i]) for i, v in enumerate(ev) if v)))
    rows.sort(key=lambda r: (r['fdr'], -r['overlap'], r['term']))
    table = pd.DataFrame(rows, columns=['source', 'term', 'native', 'fdr', 'overlap', 'term_size', 'query_size', 'genes'])
    return (table, out) if return_raw else table


def enrichr_disgenet(query, description, library='DisGeNET'):
    """Enrichr disease terms of the Fig. 6 panels (verbatim request of fetch_fig6_enrich.py): multipart addList, then
    enrich?backgroundType=<library>. Returns source/term/pval/zscore/combined/overlap/fdr/genes sorted by (fdr, pval)."""
    b = '----GeneRhythmBoundaryFig6'
    body = (f'--{b}\r\nContent-Disposition: form-data; name="list"\r\n\r\n' + '\n'.join(query)
            + f'\r\n--{b}\r\nContent-Disposition: form-data; name="description"\r\n\r\n{description}\r\n--{b}--\r\n').encode()
    uid = json.loads(urllib.request.urlopen(urllib.request.Request(
        ENRICHR_ADD, data=body, headers={'Content-Type': f'multipart/form-data; boundary={b}', 'User-Agent': 'python-client'}),
        timeout=60).read())['userListId']
    enr = json.loads(urllib.request.urlopen(urllib.request.Request(
        f'{ENRICHR_ENRICH}?userListId={uid}&backgroundType={library}', headers={'User-Agent': 'python-client'}), timeout=60).read())
    return pd.DataFrame([dict(source=library, term=str(r[1]), pval=float(r[2]), zscore=float(r[3]), combined=float(r[4]),
                              overlap=len(r[5]), fdr=float(r[6]), genes=';'.join(r[5])) for r in enr.get(library, [])]
                        ).sort_values(['fdr', 'pval'])


def annotate_peaks(peaks, gtf_path):
    """Promoter genes (TSS +/- 2 kb), nearest gene and its TSS distance (03_prep_t2d_arsenic_clean.py). peaks: chr, start, end."""
    gtf = pd.read_csv(gtf_path, sep='\t', comment='#', header=None, usecols=[0, 2, 3, 4, 6, 8], names=['chr', 'kind', 'start', 'end', 'strand', 'attr'])
    gtf = gtf[gtf.kind == 'gene']
    gtf['gene'] = gtf.attr.str.extract(r'gene_name "([^"]+)"')[0]
    gtf = gtf.dropna(subset=['gene'])
    gtf['chr'] = 'chr' + gtf.chr.astype(str).replace({'MT': 'M'})
    gtf['tss'] = np.where(gtf.strand == '+', gtf.start, gtf.end)
    prom, near, dist = [], [], []
    for r in peaks.itertuples():
        t = gtf[gtf.chr == r.chr]
        hit = t[(t.tss + PROMOTER_BP >= r.start) & (t.tss - PROMOTER_BP <= r.end)]
        prom.append(';'.join(sorted(set(hit.gene))))
        centre = (r.start + r.end) / 2
        k = int(np.argmin(np.abs(t.tss.to_numpy() - centre)))
        near.append(t.gene.iloc[k]); dist.append(int(abs(t.tss.iloc[k] - centre)))
    peaks = peaks.copy()
    peaks['promoter_genes'], peaks['nearest_gene'], peaks['nearest_tss_distance'] = prom, near, dist
    return peaks


def link50(ann):
    """Peak -> genes: promoter genes, else the nearest gene within 50 kb (02_run_keepribo_rankswap.py). ann indexed by feature."""
    ann = ann.fillna('')
    pg = {f: [g for g in str(v).split(';') if g] for f, v in ann.promoter_genes.items()}
    dist_ = pd.to_numeric(ann.nearest_tss_distance, errors='coerce').fillna(-1)
    return {f: (pg[f] or ([ann.nearest_gene[f]] if ann.nearest_gene[f] and 0 <= dist_[f] <= LINK_MAX_BP else [])) for f in ann.index}


def primed(only_peaks, links, rna_testable, rna_drg, rna_deg):
    """Primed genes: linked to a frequency-only peak, RNA-testable (finite P), not RNA DRG, not RNA DEG; first peak kept."""
    out = {}
    for p in only_peaks:
        for g in links.get(p, []):
            if g in rna_testable and g not in rna_drg and g not in rna_deg and g not in out:
                out[g] = p
    return out
