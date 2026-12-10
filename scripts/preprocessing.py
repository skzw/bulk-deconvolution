from deconv.data import load_tpm, split_pbmc_and_sorted, load_flow_proportions, match_samples, build_signature
import pandas as pd
import polars as pl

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



signature = build_signature(sorted_cells, FINE_TO_BROAD, "925L")

        

