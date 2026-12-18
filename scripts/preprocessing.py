from deconv.data import load_tpm, split_pbmc_and_sorted, load_flow_proportions, match_samples, build_signature, to_matrix, select_markers, run_nnls
import pandas as pd
import polars as pl
from scipy.optimize import nnls
import numpy as np
from scipy.stats import pearsonr

BROAD = ["T CD8", "T CD4", "B cells", "Monocytes", "NK", "DCs"]

tpm = load_tpm("data/GSE107011_Processed_data_TPM")
pbmc, sorted_cells = split_pbmc_and_sorted(tpm)
# pbmc are the mixtures to unmix
# sorted cells is the raw material for the signature
print(pbmc.shape, sorted_cells.shape)
print(pbmc)
print("---------------------------")


flow = load_flow_proportions("data/mmc7.xlsx","GSE107019 (Our S13 cohort)")
# true answers to check against -> reference

pbmc_m, flow_m = match_samples(pbmc, flow)
print(pbmc_m.shape, flow_m.shape)

FINE_TO_BROAD = {
    "CD8_naive": "T CD8", 
    "CD8_CM": "T CD8", 
    "CD8_EM": "T CD8", 
    "CD8_TE": "T CD8",
    "CD4_naive": "T CD4", 
    "TFH": "T CD4", 
    "Treg": "T CD4", 
    "Th1": "T CD4",
    "CD4_TE": "T CD4",
    "Th1/Th17": "T CD4", 
    "Th17": "T CD4", 
    "Th2": "T CD4",
    "B_naive": "B cells", 
    "B_NSM": "B cells", 
    "B_SM": "B cells", 
    "B_Ex": "B cells",
    "C_mono": "Monocytes", 
    "I_mono": "Monocytes", 
    "NC_mono": "Monocytes",
    "NK": "NK",
    "pDC": "DCs", 
    "mDC": "DCs",
}



signature = build_signature(sorted_cells, FINE_TO_BROAD, "453W")
pbmc_sample = pbmc.get_column('453W_PBMC').to_numpy()

props, _ = nnls(to_matrix(signature), pbmc_sample)

props = props/props.sum()
print(props)

cell_types = signature.drop(signature.columns[0]).columns
print(cell_types)
print(dict(zip(cell_types, props.round(3))))
print(flow_m.loc["453W", cell_types])
print(signature)

gene_col = signature.columns[0]
genes = signature.get_column(gene_col).to_numpy()
print(genes)

sig_without_genes = signature.drop(signature.columns[0])
print(sig_without_genes.max_horizontal()>=10)




sample = "453W"
marker_ids = select_markers(signature, n=50)
sig_m = signature.filter(pl.col(gene_col).is_in(marker_ids))
b = pbmc_m.filter(pl.col(gene_col).is_in(marker_ids)).get_column(f"{sample}_PBMC").to_numpy()

props, _ = nnls(to_matrix(sig_m), b)
print(dict(zip(cell_types, (props / props.sum()).round(3))))
print(flow_m.loc[sample, cell_types])

print("-----New code-----------")
res = run_nnls(pbmc, sorted_cells, FINE_TO_BROAD)
print(res)
print(res.shape, res.sum(axis=1))
print(res.loc["453W_PBMC"])

def evaluate(pred: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Pearson r and RMSE per cell type. Returns cell types × [r, rmse]."""
    pred_copy = pred.copy()
    pred_copy.index = pred_copy.index.str.removesuffix("_PBMC")
    shared_samples = pred_copy.index.intersection(truth.index).sort_values()
    pred = pred_copy.loc[shared_samples]
    truth = truth.loc[shared_samples]
    truth = truth[BROAD]
    truth = truth.div(truth.sum(axis=1), axis=0)
    metrics = {}
    for c in BROAD:
        p = pred[c].to_numpy()
        t = truth[c].to_numpy()
        rmse = np.sqrt(np.mean((p-t)**2))
        r, _ = pearsonr(p, t)
        metrics[c] = {"r" : r, "rmse": rmse}
    return pd.DataFrame.from_dict(metrics, orient='index')

t = flow_m[BROAD]
t = t.div(t.sum(axis=1), axis=0)
print(evaluate(t, t))         # r = 1.0, rmse = 0.0
print(evaluate(res, flow_m))

all_metrics = {}
markers_to_run = [20, 50, 100, 200]
for n in markers_to_run:
    res = run_nnls(pbmc, sorted_cells, FINE_TO_BROAD, n_markers=n)
    print(evaluate(res, flow_m))
    print(res)
    all_metrics[n] = evaluate(res, flow_m)

table = pd.concat(all_metrics, names=["n_markers", "cell_type"])
print(table)
table["r"].unstack("n_markers").round(2)







    