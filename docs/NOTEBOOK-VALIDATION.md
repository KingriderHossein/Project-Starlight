# Notebook validation — v1.1.0

## Corrected delivery contract
The v1.0.0 repository supplied Python functions and scripts but no .ipynb files. Version 1.1.0 adds three editable, directly runnable notebooks without changing the judge implementation or CLI analysis. Each uses a fresh kernel, with dependent cells executed top to bottom. The PCA and GNB class definitions remain intact; individual method invocations and numerical checks have separate cells. Educational edits do not automatically change the standalone judge source.

## Execution evidence (local isolated Linux environment)
- Python 3.13.5; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0; matplotlib 3.10.8; nbformat 5.10.4; nbclient 0.10.4; ipykernel 7.2.0.
- Restored v1.0.0 source from hash-verified artifacts; 31 existing unittest tests passed.
- Each notebook was schema-validated with nbformat and executed with NotebookClient in a fresh python3 kernel (allow_errors=False, project root as working directory).
- 01_Custom_PCA.ipynb: 14 code cells passed; eigenvalues 2.8826 and 1.8569; variance 98.74%; MSRE 0.012604.
- 02_Gaussian_Naive_Bayes.ipynb: 7 code cells passed; exact four-line output and STAR QSO predictions checked against standalone program.
- 03_SDSS17_Analysis.ipynb: 21 code cells passed with supplied archive.zip; 99,999 clean records, eight k values; same split SHA, eigenvalues, loadings, MSRE, accuracy, macro-F1 and confusion matrices for both priors as published reference. All predictions agree with NumPy reference; six figure-bearing cells and six generated PNGs verified.
- Total: 42 code cells passed, 3 independent notebook executions. The notebooks are committed without cached outputs, so results are computed on the user's machine.
- Git blob IDs of tested notebook files: 4fb1d1a60190104dfb7da9dfd6ff04c5dbf3b919, e4628c950ac851394ff631d94706126b7cb9470f, 45fa071fca78b9b910f6bf1f0423ac09398d0681, respectively.

## Reproduce
Use requirements-notebook.txt, original archive.zip in root, and open the notebooks from the project root. Run all cells sequentially. For a terminal-based validation (nbclient installed), execute:
```
jupyter execute --timeout=600 01_Custom_PCA.ipynb 02_Gaussian_Naive_Bayes.ipynb 03_SDSS17_Analysis.ipynb
python -m unittest discover -s tests -v
```
The original data is not committed. Fresh analysis outputs are ignored by Git. The experiment is a fixed reproducibility run, not a new independent model-selection experiment. The original report and numerical algorithms are unchanged. The user's Windows environment and Quera's official judge have not been tested by this run. No independent human reviewer or hosted CI run is claimed.
