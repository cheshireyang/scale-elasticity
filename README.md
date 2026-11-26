# Scale Elasticity: Interventional Measurement, Multi-Band Trade-Offs, and Empirical Diagnosis of Adaptive Focusing in Neural Networks

**Author:** Dekun Yang (Zhejiang University)  
**Email:** pauliyangwork@gmail.com  
**ORCID:** [0009-0002-3496-3596](https://orcid.org/0009-0002-3496-3596)

## Overview

This repository accompanies the preprint *"Scale Elasticity: Interventional Measurement, Multi-Band Trade-Offs, and Empirical Diagnosis of Adaptive Focusing in Neural Networks"*. It contains the complete analysis, simulation, training, and evaluation code, alongside all raw evaluation JSON results across **404 models spanning four empirical pillars**:

- **Theory & Numerical Verification (`code/theory_sim.py`, `code/theory_corollary.py`)**: Exact verification of Theorem 1, Corollary 1 ($S$-band minimax fixed-focus lower bound), and Proposition 1 ($\tau$-agnostic clean-calibrated `CleanCal` and $(\sigma,\tau)$-agnostic relative minimum-band `BlindRel` energy gating).
- **Pillar 1 (`code/pillar1_synth.py`, `results/pillar1/`)**: 160 controlled five-seed models across CNN (PreAct ResNet), ViT, MLP-Mixer, and bidirectional diagonal SSM (S4D) on `ScaleShortcut-4` (Task 1A & Task 1B).
- **Pillar 2 (`code/imagenet_lens.py`, `code/timm_cohort.py`, `code/r50_zoo.py`, `results/imagenet/`)**: 114 pretrained ImageNet-1K models ($N=85$ cross-architecture `timm` cohort; $N=29$ fixed-architecture ResNet-50 zoo), including FFT vs. Haar cross-basis invariance ($n=12$) and probe convergence ($n=256$ vs. $1{,}000$).
- **Pillar 3 (`code/train_cifar.py`, `code/eval_cifar.py`, `code/eval_cifar_extra.py`, `code/train_imnet20.py`, `code/build_imnet20_inc.py`, `results/cifar/`, `results/cifar_extra/`, `results/imnet20/`)**: 89 CIFAR-10 models (standard 100-epoch WideResNet-40-2, PreAct ResNet-18, ViT, MLP-Mixer, SSM; including APR-P and AFA frequency baselines) and 36 high-resolution $224\times 224$ ImageNet-20 models evaluated on official 15-corruption Hendrycks `imagecorruptions` ImageNet-C.
- **Pillar 4 (`code/llm_lens.py`, `code/llm_lens_cuda.py`, `code/llm_distractor_probe.py`, `results/llm/`, `results/llm_distractor/`)**: 5 instruction-tuned language models (SmolLM2-135M and Qwen2.5-0.5B/1.5B/3B/7B, 2,400 prompts) on context-span elasticity and non-tautological salient distractor injection.

## Reproducing All Tables and Figures From Saved Evaluation JSONs

All tables, statistical tests (84-test matrix BH-FDR, Holm–Bonferroni, bootstrap 95% CIs, exact QR leave-one-out $\Delta R^2_{\mathrm{LOO}}$), and figures in the paper can be regenerated directly from `results/`:

```bash
python code/analyze_all.py
python code/make_figures.py
```

Master aggregated statistics are written to `results/summary_all.json`, and all 8 publication figures are saved under `figures/`.

## License

- Manuscript (`Scale_Elasticity_Dekun_Yang.pdf`): Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- Source code (`code/`): **MIT License**.

## Citation

```bibtex
@misc{yang2026scaleelasticity,
  title   = {Scale Elasticity: Interventional Measurement, Multi-Band Trade-Offs, and Empirical Diagnosis of Adaptive Focusing in Neural Networks},
  author  = {Yang, Dekun},
  year    = {2026},
  note    = {Preprint, Zhejiang University, ORCID: 0009-0002-3496-3596},
  publisher = {Zenodo}
}
```
