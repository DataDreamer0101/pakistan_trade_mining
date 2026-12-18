# Export Basket Mining & Buyer-Country Profiling of Pakistan's Global Trade (2017–2024)

This 5th-semester Data Mining project (Air University, Islamabad) treats Pakistan's bilateral exports as annual market baskets: each **(Importing Country, Year)** pair is a transaction, and the Harmonized System (HS) products it imports are its basket items. Using **CEPII BACI HS17 (release `V202601`, 2017–2024)**, the pipeline filters **89.2 million** global trade flows down to **521,470 Pakistani export records** totaling **$253.51 billion USD**.

## Key Findings

- **Sialkot drives the strongest co-export signals:** Pliers/tools, scissors, and manicure sets (`8203 ↔ 8213 ↔ 8214`) dominate top association rules by Lift (**4.6×–5.8×**), while mass-market textiles compress Lift because nearly every country buys them.
- **Actionable 2024 cross-sell gaps:** Cross-referencing strong 1→1 rules against active 2024 baskets uncovered **119 missing-item opportunities** (e.g., Colombia, Denmark, Russia, and Thailand importing `8203` tools without `8213` scissors, Lift **5.34×**).
- **Post-COVID consolidation:** Between pre-COVID (`2017–2019`) and post-COVID (`2022–2024`), 1→1 rules rose from **1,243** to **1,435**, led by `8213 → 3926` (scissors → plastic articles, **+0.596 Lift**, confidence **79.1% → 91.3%**).
- **Buyer segmentation & "noise" mega-partners:** **K-Means (`k = 10`)** gives the best full-coverage segmentation (`Silhouette = 0.302`, `0%` noise). **HDBSCAN (`min_cluster_size = 20`)** isolates **5 ultra-pure cores** while flagging Pakistan's most diversified mega-partners (**China $19.97B, Afghanistan $9.08B, Italy $7.75B, UAE $6.80B, Saudi Arabia $4.23B**) as density "noise (−1)".
- **Cluster migration (2017 → 2024):** Among **166** active countries, **95 stayed put (57.2%)** and **71 switched clusters (42.8%)**, notably upgrading into Cluster 4 (Apparel & Linen Giants, including the **USA: $3.65B → $5.39B**).
- **2×–6× unit-price premiums:** Within identical HS-4 codes, **Switzerland ($9,978/MT)** pays >2× the **UAE ($4,372/MT)** for bed linen (`HS-6302`), while the **USA ($1,521/MT)** pays **4×–6×** bulk buyers like **Mali ($224/MT)** for rice (`HS-1006`).
- **Non-linear trade geometry:** **t-SNE (`TW = 0.976`)** and **UMAP (`TW = 0.972`)** vastly outperform **2D PCA (`TW = 0.634`, 6.3% variance retained)**.

## Algorithms & Empirical Complexity Summary

All 11 runs were benchmarked using `time.perf_counter()` (wall-clock runtime) and `tracemalloc` (peak Python RAM):

| Method | Shape | Complexity (Big-O) | Time (s) | Peak RAM (MB) | Key Metric |
| :--- | :---: | :--- | :---: | :---: | :--- |
| Correlation (Pearson) | 1,441 × 16 | *O*(*n*·*d*²) | 0.0021 | 0.211 | *r* & *p*-value |
| Correlation (Spearman) | 1,441 × 16 | *O*(*n* log *n*·*d*²) | 0.0093 | 0.460 | *ρ* & *p*-value |
| DBSCAN (`eps = 0.616`) | 1,441 × 96 | *O*(*n* log *n*)–*O*(*n*²) | 0.0579 | 3.086 | 4 cl., 10.2% noise, Sil = 0.175 |
| Hierarchical (Ward) | 1,441 × 96 | *O*(*n*² log *n*) / *O*(*n*²) mem | 0.1166 | 8.976 | Coph = 0.647, Sil = 0.221 |
| PCA (96 → full) | 1,441 × 96 | *O*(*n*·*d*²) | 0.1432 | 0.367 | 2D var = 6.3%, TW = 0.634 |
| K-Means (`k = 10`) | 1,441 × 96 | *O*(*t*·*k*·*n*·*d*) | 0.3561 | 1.236 | 0% noise, Sil = 0.302, CH = 215.9 |
| HDBSCAN (`min_size = 20`) | 1,441 × 96 | *O*(*n*²) worst | 0.5922 | 1.647 | 5 cl., 55.2% noise, Sil = 0.611 |
| Apriori (`low_memory=True`) | 1,404 × 88 | *O*(2^M) worst | 1.6783 | 13.152 | 21,092 frequent itemsets |
| FP-Growth (HS-4) | 1,404 × 88 | *O*(*n*·*k*) FP-tree | 9.1615 | 40.523 | 21,092 frequent itemsets |
| t-SNE (`perplexity = 30`) | 1,441 × 96 | *O*(*n* log *n*) Barnes-Hut | 10.5694 | 9.569 | KL = 0.671, TW = 0.976 |
| UMAP (`n_neighbors = 20`) | 1,441 × 96 | ~*O*(*n*^1.14) | 41.0397 | 65.946 | TW = 0.972 *(incl. Numba JIT)* |

**Why real-world speed overturned Big-O:** Vectorized C-level NumPy **Apriori** beat Python-tree **FP-Growth** by **5.5×–6.1×** across all tested `min_support` thresholds (`0.22`, `0.17`, `0.12`) because pre-filtering to 88 relatively dense HS-4 columns with `max_len = 3` limited prefix sharing. **UMAP** trailed **t-SNE** and **PCA** due to first-call **Numba JIT compilation** overhead.

## Repository Structure
├── 01_ingest_and_eda.ipynb              # BACI filtering (i=586), audit, matrices & correlations
├── 02_basket_rules_fp_apriori.ipynb     # Apriori vs FP-Growth, COVID shift, 2024 cross-sell gaps
├── 03_clustering_pca_umap_tsne.ipynb    # PCA, t-SNE, UMAP, K-Means, Ward, DBSCAN, HDBSCAN
├── 04_benchmarks_and_report.ipynb       # Master benchmarks, migration, HDBSCAN noise & unit prices
├── src/
│   └── utils.py                         # Shared profiling (time/RAM) & HS label mapping helpers                                         # Gitignored (download separately; see below)
└── .gitignore


## How to Reproduce

1. **Download the raw dataset:** Get **BACI HS17 Release `V202601` (2017–2024)** from the [CEPII BACI portal](https://www.cepii.fr/DATA_DOWNLOAD/baci/doc/baci_webpage.html) and place the annual CSVs (`BACI_HS17_Y2017_V202601.csv`–`Y2024`), `country_codes_V202601.csv`, and `product_codes_HS17_V202601.csv` inside `data/raw/`. *(Raw files are excluded from Git via `.gitignore` because they exceed GitHub's 100 MB per-file limit.)*
2. **Install dependencies:**
```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn mlxtend hdbscan umap-learn networkx pyarrow

```


3. **Run notebooks in order:** Execute `01_ingest_and_eda.ipynb` → `02_basket_rules_fp_apriori.ipynb` → `03_clustering_pca_umap_tsne.ipynb` → `04_benchmarks_and_report.ipynb`. All stochastic steps use `random_state = 42`.

## Author & Course

* **Author:** `Ahmed Ali Subhani`
* **Course:** Data Mining (5th Semester) — Air University, Islamabad
* **Date:** 19 December 2026
