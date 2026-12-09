import polars as pl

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


