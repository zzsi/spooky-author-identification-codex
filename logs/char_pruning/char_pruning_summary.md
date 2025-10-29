# Char pruning diagnostics (2025-10-29)

`max_df=0.9` removes character n-grams that appear in ≥90% of training documents. Tables below summarise the most affected shards and highlight skewed features near the cutoff.

## Retained n-grams close to the cutoff (0.80 ≤ coverage < 0.90)
| ngram | doc_ratio | doc_ratio_EAP | doc_ratio_HPL | doc_ratio_MWS |
| --- | --- | --- | --- | --- |
|  th | 0.873 | 0.855 | 0.923 | 0.849 |
| the | 0.808 | 0.791 | 0.865 | 0.778 |

## Author-skewed n-grams near the cutoff (sorted by coverage range)
| ngram | doc_ratio | author_range | doc_ratio_EAP | doc_ratio_HPL | doc_ratio_MWS |
| --- | --- | --- | --- | --- | --- |
|  the | 0.786 | 0.097 | 0.772 | 0.845 | 0.748 |
| the | 0.808 | 0.087 | 0.791 | 0.865 | 0.778 |
| he  | 0.787 | 0.085 | 0.768 | 0.843 | 0.758 |
|  th | 0.873 | 0.073 | 0.855 | 0.923 | 0.849 |
