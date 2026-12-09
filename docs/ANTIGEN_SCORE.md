# Linear PhIP-Seq survival score

`phipsurv-score` is a second survival workflow in **phipsurv**. The original
`phipsurv` command still runs XGB-Cox. The new command builds an interpretable
elastic-net Cox peptide score inspired by [Björk et al.](https://github.com/johannesbjork/microbiome_cancer_risk_score),
with held-out validation and external cohorts. In HCC it models **overall
survival after ICI**, not future cancer incidence.

## Install and run

Install the package in an environment with its existing survival dependencies:

```bash
python -m pip install -e .
phipsurv-score fit -c configs/score_hcc_ici.yaml --out /private/results/HCC_ICI
```

The example expects a full `HCC-MUW` checkout beside `phipsurv`. Change the
paths and metadata column names for other cohorts. For a pipeline check use
`--repeats 1`; use prespecified settings for research results. Outputs
contain patient-level scores and belong in a private results directory. Each
run requires a new or empty `--out` directory so old plots cannot masquerade
as current results.

## Input choices

| Data | YAML input settings | Model representation |
| --- | --- | --- |
| Matrix, peptide rows × patient columns | `data_input_mode: matrix`, `transposed: true` | `binary` (0/1), `continuous` (already transformed), `raw_fold_change` (positive raw ratios) |
| Matrix, patient rows × peptide columns | `data_input_mode: matrix`, `transposed: false` | Same three choices |
| Per-patient *enriched ID lists* | `data_input_mode: sample-files`, `sample_file_peptide_column: ID`; omit `sample_file_value_column` | `binary`; union of peptide IDs, absence coded 0 |
| Per-patient **complete numeric tables** | `data_input_mode: sample-files`, `sample_file_value_column: fold_change` | `raw_fold_change` (log2 transformed), or `continuous` (already transformed) |

Sample-files input may be a directory matching `sample_file_patterns`, or a
tab-delimited manifest with optional `sample_name<TAB>path` header and one
`sample_name<TAB>path` per patient. Manifest IDs override filename parsing;
for directory input configure `sample_name_regex` or use exact file stems.
Excel, CSV and TSV per-patient files are supported. Numeric per-patient
tables must contain **the same peptide panel for every person**; the loader
refuses to turn an unmeasured peptide into zero. Matrix prediction also
requires all model-selected columns. In a per-patient enriched *list*, an
absent ID means no enriched call and is zero. Verify the assay library was
the same in all patients. Reactivity is not organism abundance.

`continuous` inputs may contain missing values; each model estimates
imputation medians on its own training fold. `raw_fold_change` requires
positive observed ratios and transforms them to log2. `binary` rejects
non-0/1 and missing entries. Run the representations in separate output
directories, and do not choose one using external outcomes.

## Models, output and limits

In each outer training fold, the code ranks peptides by the signed univariate
Cox score, fits an elastic-net path, and tunes regularization by inner
validation C-index. These steps repeat within every inner fold. Peptide-only,
clinical-only and simultaneous peptide-plus-clinical models use identical
outer splits. Clinical variables are named in YAML, with `log1p` or identity
transformations. Code categorical predictors numerically before use. The
joint model retains clinical predictors unpenalized. Only **pretreatment**
values belong here; response and disease control are post-baseline outcomes.

Outputs include `development_heldout_scores.csv`,
`development_fold_metrics.csv`, `peptide_stability.csv`, frozen
`model_*.joblib` files (including `model_stability.joblib` when possible),
external score files, score-group feature summaries,
plots and `summary.json`. An exploratory development Cox table adjusts the
averaged held-out peptide score for configured clinical variables and
`adjustment_categorical` (e.g. centre); its p values do not correct for
development-cohort feature selection. Peptide `mean_beta_including_zeros` is averaged
across repeated outer training models; `stable` uses frequency and
conditional sign thresholds. Positive coefficients increase modelled death
hazard; negative coefficients decrease it. The optional stability score is
evaluated externally only: feature stability was calculated across all
development patients. Neither score-group reactivity nor annotations prove
a mechanism or an independently validated HR per antigen.
Setting `group_holdout_column: Centre` refits each model without one centre
and reports predictions and metrics for that centre in `group_heldout_*.csv`.
This checks centre transfer but does not replace the independent Graz test.
If the development median ties all scores on one side, `risk_group` is
`unstratifiable`: use the continuous score and omit a KM split.

The internal fold SD is not a confidence interval. External bootstrap
intervals with few events are exploratory. Each validation cohort needs
positive time and 0/1 event values. If an external clinical column is
entirely absent (as with AFP in the HCC Graz cohort), clinical and joint
models are marked not evaluable there; peptide-only is still assessed.
Published scores require the **same samples, endpoint, horizon, and held-out
predictions** for a fair comparison.
To compare the original phipsurv external score, add
`reference_external_scores: {Graz: /private/path/phipsurv_graz.csv}` under
`survival.score`. The CSV needs `sample_id,score`, with larger scores meaning
higher death hazard and a frozen model/feature list from development. The
workflow enforces exactly matching IDs and reports paired external C-index
and AUC differences with patient-bootstrap intervals. Training SHAP scores
selected with a development `maxstat` cutoff are not held-out predictions.
For an original phipsurv **external validation** result, export its indexed
`risk_scores_test` series before rerunning `fit` in a fresh output directory:

```bash
phipsurv-score export-phipsurv \
  --validation-joblib /private/results/validation_XGB-survivalCox_HCC-ICI_HCC-eICI_420.joblib \
  --out /private/results/phipsurv_graz.csv
```

Use the actual validation filename and verify the external cohort is Graz.
This command refuses nested-training or SHAP-only files. Joblib files must
come from a trusted source.

## Score an unlabelled cohort

```bash
phipsurv-score predict -c configs/score_hcc_ici.yaml \
  --model /private/results/HCC_ICI/model_peptide.joblib \
  --data-input /private/data/new_enrichment_manifest.tsv \
  --data-input-mode sample-files \
  --out /private/results/new_patient_scores.csv
```

For `model_clinical.joblib` or `model_combined.joblib`, also pass
`--clinical-metadata` with `SampleName` and the baseline clinical columns.
The optional `model_stability.joblib` also works with `predict`; its weights
were selected using repeated development fits, so evaluate it on a separate
cohort. It has no development held-out performance estimate.
Scores use the frozen development mean, standard deviation and median
cutoff; higher scores mean higher modelled death hazard. Load only trusted
joblib files. FC models need the same assay scale and panel at prediction.
A score is a relative prognostic ranking, not a calibrated absolute
probability of death without an independently assessed baseline survival.
