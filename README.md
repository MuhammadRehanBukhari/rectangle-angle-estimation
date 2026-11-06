# Rectangle angle estimation

Estimate the rotation of a grayscale rectangle from -10 to +10 degrees. The project compares a classifier, a matched continuous regressor and a non-neural geometric reference. Presentation slides are intentionally excluded.

## Folders
- `data/`: 1,000 original PNGs and the saved 700/150/150 split CSVs. Already extracted; no unzip step.
- `src/`: numbered, self-contained notebooks with comments, equations and plots.
- `models/`: one selected validation checkpoint per planned training run.
- `results/`: measured scores, predictions, histories and figures.
- `docs/`: assignment, focused literature review, reference table and relevant papers.

## Setup
Use Python 3.14 (the recorded execution environment) and a virtual environment. In PowerShell, from this project folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter lab
```

Choose this environment's Python kernel. The project uses CPU PyTorch and does not require torchvision or a GPU. The exact versions used are recorded in `docs/environment.json`.

## Notebook order
1. `01_Data_Generation_and_Checks.ipynb`: original generator, data preview and leakage checks.
2. `02_Literature_and_Design.ipynb`: assigned sources and relevant research, including work after 2022.
3. `03_Geometric_Baseline.ipynb`: intensity-weighted moments, without training.
4. `04_ResNet20_Baseline.ipynb`: small-image ResNet adapted from He et al.
5. `05_Compact_Residual_Classifier.ipynb`: compact classifier and hard-versus-Gaussian targets.
6. `06_Compact_Residual_Regressor.ipynb`: same features, one continuous output.
7. `07_Comparison.ipynb`: only the selected classifier versus regressor: clean scores, precision, boundaries and computational cost.
8. `08_Robustness_Experiments.ipynb`: extra augmentation and corruption experiment.
9. `09_Model_Choice_Experiments.ipynb`: controlled validation comparisons and three training seeds.

 Notebooks are supplied executed. Training cells load completed checkpoints when settings and dataset hashes match; a missing checkpoint triggers training. Each run uses 200 epochs. Model notebooks expose `RETRAIN=False`; change it only to repeat that run. No local helper modules are needed.

## Selected comparison checkpoints

The comparison notebook evaluates `models/classifier_augmented.pt` and `models/regressor_augmented.pt` on clean images. Both use the same augmented training procedure and were selected using validation results. The clean-trained models (`classifier.pt` and `regressor.pt`), baseline, hard-label control and extra seed files support the separate experiments.

## Evaluation rules
Main NN models use seed 123. Checkpoints use clean validation results only. Seeds 42 and 7 measure variability; no seed is selected from test performance. Training uses four CPU threads per run. Timing uses four threads, consistently for all methods. There is one network pass per image, without test-time ensembles. Classifier accuracy measures nearest-integer labels. Regression MAE and RMSE are the main precision measures; its rounded accuracy is secondary. Outputs of the regressor are clipped to the known interval.

The existing data and test split were examined in earlier project work. These results are exploratory, not a new untouched benchmark. Geometry may beat NNs on clean synthetic rectangles; this is a valid result. Training augmentation changes tensors in memory and never overwrites the dataset.

## Submission
See `docs/task_checklist.md` for assignment coverage. Slides are the only intentionally omitted task. The submission ZIP contains this folder's source, data, documentation, checkpoints and results, without virtual environments, caches or Git metadata.

## Checkpoint provenance

The six clean compact-model seed runs were trained in earlier project work and retained after exact checks of all clean prepared inputs and validation predictions. State-dictionary names were adapted to the self-contained rebuilt code. These are not newly repeated runs. The ResNet-20 baseline, hard-label control and augmented variants are newly trained for this folder. See `docs/checkpoint_provenance.json`. Historical training time for the seed-123 clean models was not recorded and is left blank in the cost table.

## Measured conclusions

- moments: test class agreement 100.00%, MAE 0.00112 degrees, RMSE 0.00187 degrees.
- resnet20_baseline: test class agreement 84.00%, MAE 0.27578 degrees, RMSE 0.34195 degrees.
- classifier: test class agreement 93.33%, MAE 0.25013 degrees, RMSE 0.30212 degrees.
- regressor: test class agreement 92.00%, MAE 0.08206 degrees, RMSE 0.10689 degrees.

The Gaussian-target classifier changed validation accuracy by +10.00 percentage points relative to the matched hard-label compact model. This single-seed result does not prove an optimal Gaussian width.

- classifier augmentation: clean MAE change -0.00205 degrees; mean stress MAE change -0.49175 degrees (negative is better).
- regressor augmentation: clean MAE change -0.02064 degrees; mean stress MAE change -0.18170 degrees (negative is better).

The comparison notebook uses the following validation-selected NN checkpoints. Clean-trained results remain available in the model and experiment notebooks:
- Classification: `models/classifier_augmented.pt`. Test class agreement 92.67%, MAE 0.24808 degrees.
- Regression: `models/regressor_augmented.pt`. Test class agreement 95.33%, MAE 0.06141 degrees.

Geometric moments remain the practical clean-image reference. Seed 123 was fixed before these runs. Three-seed results describe the clean models; the selected augmented variants currently have one seed.
