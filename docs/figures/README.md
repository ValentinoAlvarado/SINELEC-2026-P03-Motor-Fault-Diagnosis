# P03 publication figures

Run from repository root:

```powershell
.\.venv\Scripts\python.exe scripts\plot_paper_figures.py
```

Select a run with `--run-id <run-id>`. Outputs are written to `outputs/paper_figures/<run-id>/` as 600-dpi PNG and vector PDF, with `figure_manifest.json` and README. Figures include workflow, model comparison, acquisition-level confusion matrices, per-class metrics, accuracy by held-out load, and descriptive feature correlation. No waveform, FFT, or feature-importance results are fabricated.
