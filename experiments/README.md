# Revised experiments

Copy these scripts next to `ars_eval.py` from (https://github.com/mathacker23/ARS_Latest).

- `ars_ext.py`: forward–backward marginal decoder, no-repeat constraint, neighbour-aware unigram baseline, and BIC with MLE likelihood on a common conditioning set and the effective dimension.
- `test_ext.py`: checks the Viterbi and marginal decoders against exhaustive enumeration (600 random cases, 0 mismatches).
- `run_revised.py CORPUS.csv OUTDIR --seq-col seq12 --fold-map results/fold_map.csv`: the full protocol. Mask seed 20260731, as in the original runs. `--fold-map` reproduces the original singer-to-fold assignment; scikit-learn 1.9 assigns some singers to different folds than the version the authors used. With the map, the original k=1,2,3 and unigram results are reproduced window by window (Hindustani 190,944/190,944 rows; Carnatic 385,486/385,488).
- `analyse_rerun.py OUTDIR E1_hindustani.csv.gz E2_carnatic.csv.gz`: recording-level means, singer-level Holm–Wilcoxon tests, reproduction check, corrected BIC.
- `clustered.py RESULTS.csv.gz [OUTPUT_PREFIX]`: singer-clustered intervals and tests for the original E1/E2 files.

`results/` holds the outputs used in the paper: `summary_means.csv` (Table 6 and the text), `singer_tests.csv`, `revised_folds.csv` (BIC), and the singer-level files for the original E1 (Hindustani) and E2 (Carnatic) results.

Data: `sequences.csv` from the authors' Drive folder (`corpora/`).
