import polars as pl
import pandas as pd
import numpy as np
from scipy.optimize import nnls
import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

GENE_COL = 0
BROAD = ["T CD8", "T CD4", "B cells", "Monocytes", "NK", "DCs"]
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

def load_tpm(path: str) -> pl.DataFrame:
    """Load a TPM matrix (genes x samples); first column = gene IDs."""
    tpm = pl.read_csv(path, separator="\t")
    return tpm


def split_pbmc_and_sorted(tpm: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split TPM into PBMC mixtures and sorted cell types (both keep gene IDs)."""
    gene_col = tpm.columns[GENE_COL]
    columns_pbmc = [col for col in tpm.columns if "_PBMC" in col]
    if not columns_pbmc:
        raise ValueError("No PBMC columns found!")
    pbmc_tpm = tpm.select([gene_col, *columns_pbmc])
    sorted_tpm = tpm.select(pl.exclude(columns_pbmc))
    return pbmc_tpm, sorted_tpm


def load_flow_proportions(path: str, sheet: str) -> pd.DataFrame:
    """Load flow cytometry proportions (samples x cell types) as fractions."""
    xl = pd.ExcelFile(path)
    flow = pd.read_excel(xl, sheet_name=sheet, header=1, index_col=0)
    flow = flow/100
    return flow

def match_samples(pbmc: pl.DataFrame, flow: pd.DataFrame) -> tuple[pl.DataFrame, pd.DataFrame]:
    """Keep only samples present in both, in the same order."""
    pbmc_stripped = [col.removesuffix("_PBMC") for col in pbmc.columns if col.endswith("_PBMC")]
    flow_ids = set(flow.index)
    shared = sorted(x for x in pbmc_stripped if x in flow_ids)
    gene_column = pbmc.columns[0]
    pbmc_matched = pbmc.select([gene_column, *[f"{s}_PBMC" for s in shared]])
    flow_matched = flow.loc[shared]
    return pbmc_matched, flow_matched

def build_signature(sorted_cells: pl.DataFrame, mapping: dict[str,str], exclude_donor: str | None = None) -> pl.DataFrame: 
    """Average sorted samples into broad cell types (genes x cell types).
    Samples from `exclude_donor` are left out (leave-one-donor-out).
    """
    fine = {c: c.split("_", 1)[1] for c in sorted_cells.columns if "_" in c}
    sample_mapping = {c: c.split("_", 1)[0] for c in sorted_cells.columns if "_" in c}
    cols_for = {}
    n_excluded = 0
    for long_name, short_name in fine.items():
        broad = mapping.get(short_name) # none for MAIT etc
        sample = sample_mapping.get(long_name)
        if sample == exclude_donor:
            n_excluded = n_excluded + 1
            logger.info("Excluded %d columns of donor %s", n_excluded, exclude_donor)
            continue
        if broad is None:
            continue
        
        cols_for.setdefault(broad, []).append(long_name)


    gene_col = sorted_cells.columns[0]
    signature = sorted_cells.select(
        pl.col(gene_col),
        *[pl.mean_horizontal(cols).alias(broad) for broad, cols in cols_for.items()]
    )
    return signature

def to_matrix(df: pl.DataFrame) -> np.ndarray:
    """Drop the gene column and return values as a NumPy array."""
    return df.drop(df.columns[0]).to_numpy()

def select_markers(
    signature: pl.DataFrame, n: int = 50, min_tpm: float = 10.0
) -> list[str]:
    """Return gene IDs of the top-n marker genes per cell type."""

    gene_col = signature.columns[0]
    genes = signature.get_column(gene_col).to_numpy()
    S = signature.drop(gene_col).to_numpy()          # genes x cell types

    # drop lowly expressed genes
    keep =  S.max(axis=1) >= min_tpm  
    genes, S = genes[keep], S[keep]

    markers = set()
    for j in range(S.shape[1]):
        # mean expression of all other cell types
        others = np.delete(S, j, axis=1).mean(axis=1)  
        # fold change
        fc = (S[:, j] + 1) / (others + 1)      
        # indices of the n largest fold changes
        top = np.argsort(fc)
        top = top[-n:]

        markers.update(genes[top])

    return sorted(markers)

def run_nnls(
    pbmc: pl.DataFrame,
    sorted_cells: pl.DataFrame,
    mapping: dict[str, str],
    n_markers: int = 50,
) -> pd.DataFrame:
    """Leave-one-donor-out NNLS. Returns samples × BROAD proportions (sum 1)."""
    results = {}
    gene_col = pbmc.columns[0]
    for sample_name in pbmc.columns[1:]:                    
        donor = sample_name.split("_",1)[0]
        sig = build_signature(sorted_cells, mapping, exclude_donor=donor)
        markers = select_markers(sig, n=n_markers)
        filtered_sig = sig.filter(pl.col(gene_col).is_in(markers))
        joined = filtered_sig.join(pbmc.select(gene_col, sample_name), on=gene_col)
        A = joined.select(BROAD).to_numpy()                     # genes × 6
        b = joined[sample_name].to_numpy()                             # genes
        x, _ = nnls(A, b)
        results[sample_name] = x/x.sum()           
    return pd.DataFrame(results, index=BROAD).T


