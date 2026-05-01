# Shortcut Learning in Colored-MNIST

This repository contains a Computer Vision project on shortcut learning in a biased Colored-MNIST setting. The central question is whether a CNN trained on color-correlated MNIST digits learns digit shape or settles into a shortcut strategy based on color and background tint.

The project was developed for the PRECOG Recruitment Tasks 2026 Computer Vision theme. It includes dataset construction, baseline training, representation analysis, Grad-CAM inspection, debiasing attempts, and robustness evaluation.

## Project Overview

A modified MNIST dataset is created where each digit class has a strongly associated color in the training/easy distribution. A hard test distribution then swaps the color mapping so that color becomes misleading. This makes it possible to test whether a model has learned the true digit shape or a spurious color shortcut.

The final dataset version applies color to both the digit foreground and the background tint. This makes the shortcut stronger than foreground-only coloring and exposes shortcut reliance more clearly.

## Repository Structure

```text
colored-mnist-shortcut-learning/
|-- notebooks/
|   |-- cv_task_0_finalversion.ipynb
|   |-- cv_task_1_final.ipynb
|   |-- cv_task_2_final.ipynb
|   |-- cv_task3_final.ipynb
|   |-- cv_task_4_MICT.ipynb
|   |-- cv_task4_gradient_surgery.ipynb
|   |-- cv_task4B_curriculum_foreground_consistency.ipynb
|   `-- task5_final.ipynb
|-- reports/
|   |-- FINAL_REPORT.docx
|   `-- FINAL_REPORT.pdf
|-- results/
|   `-- task_* output figures
`-- src/
    |-- data_utils.py
    |-- model.py
    `-- train.py
```

## Tasks

- **Task 0:** Build and verify the Colored-MNIST dataset.
- **Task 1:** Train a baseline CNN and measure shortcut reliance using easy vs hard accuracy.
- **Task 2:** Study training dynamics with checkpoints, color override tests, and neuron-level tracking.
- **Task 3:** Use Grad-CAM to inspect where the model attends during shortcut-driven predictions.
- **Task 4:** Try shortcut mitigation methods, including MICT and gradient surgery.
- **Task 4B:** Train a stronger debiasing model using curriculum foreground masking, shared-view consistency, feature alignment, and attention regularization.
- **Task 5:** Evaluate robustness under shortcut-breaking stress tests and Grad-CAM checks.

## Key Findings

- A foreground-only colored dataset was not enough to force shortcut learning; the CNN could still recover shape from the digit mask.
- Adding background tint made the shortcut much stronger and produced the expected easy-vs-hard generalization gap.
- The baseline CNN reached high easy-set accuracy but much lower hard-set accuracy, showing reliance on color.
- Training longer improved hard-set performance in some runs, but the transition away from shortcut learning was path-dependent.
- Grad-CAM showed that shortcut behavior was spatial: attention often concentrated on background/color regions rather than digit strokes.
- MICT was an informative negative result because the objective became unstable and collapsed.
- Task 4B provided the strongest debiasing framework by combining gradual foreground masking, consistency, feature alignment, and attention regularization.
- Task 5 evaluates whether the Task 4B model survives direct color-conflict and background-conflict attacks.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If you want GPU acceleration, install the PyTorch build that matches your CUDA version from the official PyTorch installation page, then install the remaining packages from `requirements.txt`.

## Running the Project

The project is notebook-first. Run the notebooks in this order for the full experiment flow:

1. `notebooks/cv_task_0_finalversion.ipynb`
2. `notebooks/cv_task_1_final.ipynb`
3. `notebooks/cv_task_2_final.ipynb`
4. `notebooks/cv_task3_final.ipynb`
5. `notebooks/cv_task_4_MICT.ipynb`
6. `notebooks/cv_task4_gradient_surgery.ipynb`
7. `notebooks/cv_task4B_curriculum_foreground_consistency.ipynb`
8. `notebooks/task5_final.ipynb`

The notebooks download MNIST through `torchvision.datasets`, so no dataset files are committed to the repository.

## Source Modules

The `src/` folder contains reusable project code:

- `data_utils.py`: color maps, dataset builders, and PyTorch dataset wrappers.
- `model.py`: CNN architectures used across the experiments.
- `train.py`: baseline and Task 4B training loops.

Most final experiment logic is still contained in the notebooks, which preserve the full analysis, plots, and observations.

## Results and Report

Generated figures are stored under `results/`. The final write-up is available in:

- `reports/FINAL_REPORT.pdf`
- `reports/FINAL_REPORT.docx`

## Notes

- Results can vary across random seeds because shortcut escape is path-dependent.
- Some notebooks were originally run in Google Colab, so paths or Drive-specific cells may need small local adjustments.
- Task 6, SAE decomposition, was not attempted due to time constraints.

