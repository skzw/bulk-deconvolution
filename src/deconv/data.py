import polars as pl
import pandas as pd

GENE_COL = 0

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
    for long_name, short_name in fine.items():
        broad = mapping.get(short_name) # none for MAIT etc
        sample = sample_mapping.get(long_name)
        if sample == exclude_donor:
            print(f"{long_name} is excluded from the signature because it contains the sampe {sample}")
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