from deconv.data import load_tpm, split_pbmc_and_sorted
import pandas as pd
import polars as pl

tpm = load_tpm("data/GSE107011_Processed_data_TPM")
pbmc, sorted_cells = split_pbmc_and_sorted(tpm)
print(pbmc.shape, sorted_cells.shape)
print(pbmc)
print("---------------------------")




def load_flow_proportions(path: str, sheet: str) -> pd.DataFrame:
    """Load flow cytometry proportions (samples x cell types) as fractions."""
    xl = pd.ExcelFile(path)
    flow = pd.read_excel(xl, sheet_name=sheet, header=1, index_col=0)
    flow = flow/100
    return flow

def match_samples(pbmc: pl.DataFrame, flow: pd.DataFrame) -> tuple[pl.DataFrame, pd.DataFrame]:
    """Keep only samples present in both, in the same order."""
    pbmc_stripped = [col.removesuffix("_PBMC") for col in pbmc.columns if col.endswith("_PBMC")]
    shared = sorted(x for x in pbmc_stripped if x in flow.index.to_list())
    print(flow.index.to_list())
    print(shared)
    gene_column = pbmc.columns[0]
    pbmc_matched = pbmc.select([gene_column, *[f"{s}_PBMC" for s in shared]])
    flow_matched = flow.loc[shared]
    print(flow_matched)
    return pbmc_matched, flow_matched

flow = load_flow_proportions("data/mmc7.xlsx","GSE107019 (Our S13 cohort)")

pbmc_m, flow_m = match_samples(pbmc, flow)
print(pbmc_m.shape, flow_m.shape)
print(flow_m.columns.tolist())


