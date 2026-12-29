# MegaScale benchmark update

The `labels` column in [megascale_data_20261229.csv](megascale_data_20261229.csv) now uses wild-type-relative `ddG_ML` values (kcal/mol) from [RosettaCommons/MegaScale](https://huggingface.co/datasets/RosettaCommons/MegaScale/tree/f27fb1f61a7e835a1c05aa7fd3c2ea9fbbdf8508/dataset3_single/data). We matched `name` and `mutation` to `WT_name` (without `.pdb`) and `mut_type` across all `dataset3_single` splits. Each substitution appears once. Pythia predictions and row order are unchanged.

All five models were evaluated on the same 177,315 single substitutions across 181 domains. We treated the 41,528 substitutions with `ddG_ML > 0` (23.42%) as stabilizing.

| Model   |      AUPRC |      AUROC | Spearman ρ |  Pearson r |
| ------- | ---------: | ---------: | ---------: | ---------: |
| Pythia  | **0.4744** | **0.7595** | **0.6114** | **0.6286** |
| MIF     |     0.4583 |     0.7489 |     0.5933 |     0.6026 |
| RaSP    |     0.4057 |     0.7282 |     0.5639 |     0.6174 |
| ABACUS2 |     0.4542 |     0.7491 |     0.5816 |     0.5414 |

Metrics are pooled across domains. AUPRC uses trapezoidal integration. Both correlations use continuous `ddG_ML` values. Scores are oriented toward stabilization. MIF uses masked-site log odds. We negated RaSP ΔΔG and used `−(S1 + S2 + PACK)` clipped to [−30, 30] for ABACUS2.

Data from [Tsuboyama et al. (2023)](https://doi.org/10.1038/s41586-023-06328-6), distributed by RosettaCommons under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
