# QuickDraw Autoencoder and Variational Autoencoder

An unsupervised deep-learning project that compares a standard autoencoder (AE) with a variational autoencoder (VAE) on a small, reproducible subset of the Google Quick, Draw! dataset.

The experiment studies reconstruction quality, latent spaces, interpolation, random generation, and the effect of using a 2-dimensional versus a 16-dimensional latent representation.

## What is included

- AE and VAE models implemented with TensorFlow/Keras.
- Five QuickDraw classes: bicycle, butterfly, cat, fish, and mushroom.
- Two latent sizes: `z=2` and `z=16`.
- Saved training histories, metrics, reconstructions, latent-space plots, interpolations, and random samples.
- The raw `.npy` datasets are stored with Git LFS.

## Results and visualizations

The generated figures are in [`results/`](results/):

- [Dataset samples](results/01_dataset_samples.png)
- [Training curves](results/02_training_curves.png)
- [AE vs VAE reconstruction comparison](results/03_test_mse_comparison.png)
- [Latent-space projections](results/04_latent_scatter_AE_z2.png) and [VAE](results/04_latent_scatter_VAE_z2.png)
- [Random samples from AE and VAE](results/05_random_samples_AE_z2.png) and [VAE](results/05_random_samples_VAE_z2.png)
- [Latent interpolations](results/06_interpolation_AE_z2.png) and [VAE](results/06_interpolation_VAE_z2.png)
- [Reconstruction-error distributions](results/07_reconstruction_error_histograms.png)
- [Original versus reconstructed images](results/08_original_vs_reconstructed.png)

Detailed numeric results are available in [`results/REPORT_RESULTS.md`](results/REPORT_RESULTS.md), [`results/metrics.csv`](results/metrics.csv), and [`results/dataset_manifest.json`](results/dataset_manifest.json).

## Project structure

```text
.
├── data/raw/        # QuickDraw .npy files tracked with Git LFS
├── results/         # Metrics, plots, and saved experiment summaries
├── dataset.py       # Loading, normalization, and dataset preparation
├── models.py        # AE and VAE architectures
├── plots.py         # Visualization helpers
├── main.py          # Training and evaluation entry point
├── requirements.txt
└── README.md
```

## How to run

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the complete experiment:

```bash
python main.py
```

For a quick smoke test that trains for two epochs:

```bash
python main.py --quick
```

The script writes refreshed plots and machine-readable summaries to `results/`. The quick mode is only for checking that the pipeline runs; the committed figures were produced by the full experiment.

## Notes on interpretation

AE and VAE loss values should not be compared directly: the VAE objective also includes the KL-divergence term. Reconstruction error, latent structure, interpolation behavior, and generated samples are more useful comparisons.

## Dataset

The project uses a selected, balanced subset of the Google Quick, Draw! bitmap data. The five classes and sample counts are documented in `results/dataset_manifest.json`.
