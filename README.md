# Bit-Level ADS-B Denoising

**AFIT MS Thesis** · Report No. AFIT-ENG-MS-26-J-001
Committee: Dr. Borghetti (Chair), Dr. Lapso, Dr. Taylor

## Overview

This project investigates whether a convolutional autoencoder (CAE) operating directly on the raw IEEE-754 binary representation of a signal can recover corrupted aircraft position data more effectively than models operating in the conventional float domain.

The application is ADS-B (Automatic Dependent Surveillance–Broadcast): the surveillance protocol aircraft use to broadcast position, velocity, and identity. ADS-B messages are vulnerable to bit-level corruption from RF interference, multipath, and receiver noise, and existing denoising approaches — including Random Forest regressors trained on float-valued inputs — treat corruption as continuous numerical error rather than as damage to a specific, structured bit encoding.

## Core Finding: Representational Asymmetry

The central claim of this work is that float-domain methods don't fail *incidentally* at high corruption rates — they fail *structurally*, because a single flipped exponent bit in an IEEE-754 float can produce an enormous, non-local jump in the represented value, and a model trained on float inputs has no way to "see" that a specific bit was the cause. A model operating on the raw bit representation, by contrast, can learn to identify and correct damage to the specific bits that matter most.

**Results:**
- The CAE achieves **~35% RMSE reduction** over a Random Forest baseline at 10% bit error rate (BER), and **~17% RMSE reduction** at 20% BER.
- Gains are driven primarily by recovery of **exponent-bit corruption**, which is where float-domain methods are structurally blind.
- A **crossover point around 25–30% BER** is identified, past which catastrophic failures (from mantissa/sign corruption in combination with exponent damage) dominate and the CAE's advantage narrows.

## Methodology

- **Staged design search** across CAE architecture variants (this repo's `experiments/` directory documents the staged progression rather than a single ablation pass), including a GCN-based pre-filter using dilated chain message passing, and decoder comparisons (MLP vs. MDN-MoE vs. deep forest).
- **Recurrent inference strategies** evaluated for sequential ADS-B message streams, with a cold-to-hot warm-start approach selected as the only strategy that is safe across all corruption regimes.
- Evaluation performed against a frozen, held-out manifest to ensure fair, apples-to-apples comparison between the CAE and RF baseline across corruption levels.

## Repository Structure

```
├── data_processing/   # ADS-B data ingestion, cleaning, noise injection
├── models/            # CAE, GCN pre-filter, and decoder architectures
├── training/          # Training loops and experiment orchestration
├── evaluation/         # Frozen-manifest evaluation and metrics
├── experiments/        # Staged design search across architecture variants
├── thesis_visuals/     # Figures and diagrams used in the thesis document
├── defense/            # Thesis defense slides and materials
└── utils/              # Shared utilities
```

## Tech Stack

Python · TensorFlow/Keras · scikit-learn (RF baseline)

## Thesis Document

The full thesis, *Bit-Level ADS-B Denoising* (AFIT-ENG-MS-26-J-001), is available in this repository: [AFIT_Thesis_Brookes.pdf](AFIT_Thesis_Brookes.pdf)
