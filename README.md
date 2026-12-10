# bulk-deconvolution
build and benchmark methods that estimate which cell types, and in what proportions, make up a bulk RNA-seq sample.

bulk = signature × proportions

bulk: the measured expression of a PBMC sample (one value per gene)
signature: what each pure cell type looks like (genes × 6 cell types)
proportions: how much of each cell type is in the sample