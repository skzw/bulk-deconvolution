from deconv.data import load_tpm, split_pbmc_and_sorted

tpm = load_tpm("data/GSE107011_Processed_data_TPM")
pbmc, sorted_cells = split_pbmc_and_sorted(tpm)
print(pbmc.shape, sorted_cells.shape)