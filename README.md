# SignalBuilder

SignalBuilder is a Python toolkit for generating synthetic, non-stationary time series with controlled
structure, intended for training and benchmarking time-series super-resolution (SR) models. It is the
generator behind **CoSiBD** (Complex Signal Benchmark Dataset for Super-Resolution), published in
*Scientific Data* (2026), and the synthetic-data source for the mixed-domain training experiments
published in *Algorithms* (2026).

Real temporal data at suitable resolutions is often hard to obtain because of ethical, economic, or
practical constraints. SignalBuilder addresses this by building signals from frequency reference points
placed within controlled intervals, so that each signal mixes smooth transitions with abrupt changes in
amplitude and frequency. Every signal is produced at a high resolution together with aligned
low-resolution versions, and every generation parameter and seed is recorded so the dataset can be
reproduced exactly.

## Publications

- **CoSiBD dataset** — Ibarra-Fiallo, J., Agudelo-Moreno, D., & Lara, J. A. (2026). A synthetic dataset
  for time series super-resolution with deep learning. *Scientific Data*, 13, 1005.
  https://doi.org/10.1038/s41597-026-07344-7
- **Mixed-domain temporal SR** — Ibarra-Fiallo, J., Agudelo-Moreno, D., & Lara, J. A. (2026). Temporal
  Super-Resolution of Non-Stationary Signals: Mixed-Domain Training and a Hybrid Wavelet–Superlet Pilot.
  *Algorithms*, 19(7), 599. https://doi.org/10.3390/a19070599

The *Scientific Data* article describes the dataset this repository generates. The *Algorithms* article
evaluates 1D convolutional SR models at 5x upsampling under synthetic-only, real-only, tuned-real, and
mixed training regimes on EEG-like signals, and finds that mixed-domain training gives the most robust
cross-domain behavior.

## The CoSiBD dataset

| Property | Value |
|---|---|
| Signals | 2,500 |
| High-resolution length | 5,000 samples over the reference domain τ ∈ [0, 4π] |
| Low-resolution levels | 150, 250, 500, and 1,000 samples, aligned with the high-resolution signal |
| Downsampling | Uniform decimation (no anti-aliasing filter) |
| Variants | Clean and noisy versions of every signal |
| Non-stationarity | Piecewise frequency modulation and spline-based amplitude envelopes |
| Formats | NumPy (`.npz`), plain text, JSON |
| Metadata | Segment structure, generation parameters, and seeds for every signal |

## How signals are generated

1. **Frequency profile** (`frequency_profiles.py`): non-uniform control points alternate between low
   (1–5 Hz) and high (20–100 Hz) frequency bands and are interpolated with a tension spline, producing
   piecewise frequency modulation.
2. **Amplitude envelope** (`amplitude_envelopes.py`): a random envelope is built either with a tension
   spline (smooth transitions) or a zero-order step function (abrupt transitions).
3. **Offset and noise** (`noise_profiles.py`): a random vertical offset is added and, with a given
   probability, localized Gaussian noise (scaled to the signal RMS) or structured noise is applied. The clean signal is
   kept alongside the noisy one.
4. **Subsampling** (`subsampling.py`, `antialiasing.py`): the high-resolution signal is decimated to each
   target length. Anti-aliasing filtering (Butterworth, Chebyshev I, elliptic) is available for
   alternative experiments but is not used for CoSiBD.
5. **Export** (`data_export.py`): signals and metadata are written as consolidated files and, optionally,
   as one file per signal.

Spline interpolators (tension, zero-order, n-degree) live in `splines.py`.

## Repository layout

```
SignalBuilder/
├── SignalBuilderC/          Core generation package and the canonical CoSiBD generator
│   ├── generate_consolidated_dataset.py   Generator used to build CoSiBD
│   ├── signal_generator.py, splines.py, frequency_profiles.py, amplitude_envelopes.py,
│   │   noise_profiles.py, subsampling.py, antialiasing.py, data_export.py
│   └── generate_*_dataset.py, analyze_amplitudes.py      Earlier and auxiliary scripts
└── SignalBuilderCLI/        Command-line interface
    ├── generate_consolidated_cli.py   Reproduces CoSiBD (wraps SignalBuilderC)
    ├── generate_signals_cli.py        Configurable generator for custom datasets
    ├── visualize_signals.ipynb        Notebook to inspect generated signals
    ├── CLI_USAGE.md                   Full option reference and examples
    └── requirements.txt
```

## Installation

Python 3.8 or later is recommended.

```bash
git clone https://github.com/DhamarAM/SignalBuilder.git
cd SignalBuilder
python -m pip install -r SignalBuilderCLI/requirements.txt
```

The core dependencies are `numpy`, `scipy`, and `tqdm`. The notebook and `analyze_amplitudes.py` also
need `matplotlib`, which is not listed in `requirements.txt`.

## Quick start

### Reproduce CoSiBD

```bash
cd SignalBuilderCLI
python generate_consolidated_cli.py
```

With no arguments the command uses the paper settings (2,500 signals, seed 42) and writes to
`SignalBuilderCLI/signals/`:

- `signals_high_resolution_5000.npz`
- `signals_subsampled_simple_150.npz`, `..._250.npz`, `..._500.npz`, `..._1000.npz`
- `signals_metadata_consolidated_2500.json`

Each `.npz` file contains `signals` (noisy, shape `(count, N)`), `clean_signals` (shape `(count, N)`),
and `t` (shape `(N,)`). The same parameters and seed always produce the same numerical signals.

### Generate a custom dataset

```bash
cd SignalBuilderCLI
python generate_signals_cli.py --num_signals 5 --seed 42 --formats npz --output_dir ./output_example --no_individual
```

The configurable generator exposes frequency bands, spline tension, amplitude range, offset, noise
probabilities, subsample sizes, optional anti-aliasing, output formats, and JSON configuration files.
See [`SignalBuilderCLI/CLI_USAGE.md`](SignalBuilderCLI/CLI_USAGE.md) for every option and an example
of each one. For exact paper reproduction, use `generate_consolidated_cli.py` instead.

### Load the data

```python
import numpy as np

high = np.load("SignalBuilderCLI/signals/signals_high_resolution_5000.npz")
low = np.load("SignalBuilderCLI/signals/signals_subsampled_simple_500.npz")

x_low, y_high = low["signals"], high["signals"]   # model input and SR target
print(x_low.shape, y_high.shape)                  # (2500, 500) (2500, 5000)
```

## Citation

If you use SignalBuilder or the CoSiBD dataset, please cite the *Scientific Data* article. If you build
on the mixed-domain training results, please also cite the *Algorithms* article.

```bibtex
@article{IbarraFiallo2026CoSiBD,
  title     = {A synthetic dataset for time series super-resolution with deep learning},
  author    = {Ibarra-Fiallo, Julio and Agudelo-Moreno, D'hamar and Lara, Juan A.},
  journal   = {Scientific Data},
  volume    = {13},
  number    = {1},
  pages     = {1005},
  year      = {2026},
  publisher = {Springer Science and Business Media LLC},
  doi       = {10.1038/s41597-026-07344-7}
}

@article{IbarraFiallo2026MixedDomainSR,
  title     = {Temporal Super-Resolution of Non-Stationary Signals: Mixed-Domain Training and a Hybrid Wavelet--Superlet Pilot},
  author    = {Ibarra-Fiallo, Julio and Agudelo-Moreno, D'hamar and Lara, Juan A.},
  journal   = {Algorithms},
  volume    = {19},
  number    = {7},
  pages     = {599},
  year      = {2026},
  publisher = {MDPI AG},
  doi       = {10.3390/a19070599}
}
```

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
