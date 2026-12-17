## [ML4PS 2026] Probabilistic Inversion of Strong Gravitational Lenses with Flow Matching Priors

<b>[Tianao Li](https://lukeli0425.github.io/)</b><sup>1,5</sup>, <b>[Jimena González](https://scholar.google.com/citations?user=01eCmXQAAAAJ&hl=en)</b><sup>1,5</sup>, <b>[Xinfeng Xu](https://palfeng.github.io/)</b><sup>1,3,5</sup>, <b>[Aggelos K. Katsaggelos](https://sites.northwestern.edu/ivpl/)</b><sup>1,5</sup>, <b>[Rebecca Willett](https://willett.psd.uchicago.edu/)</b><sup>2,5</sup>, <b>[Aleksandra Ćiprijanović](https://aleksandraciprijanovic.wordpress.com/)</b><sup>2,4,5</sup>, <b>[Tjitske Starkenburg](https://tstarkenburg.github.io/)</b><sup>1,5</sup>, <b>[Emma Alexander](https://www.alexander.vision/)</b><sup>1,5</sup>
<br>
<sup>1</sup>Northwestern University, <sup>2</sup>University of Chicago, <sup>3</sup>Zhejiang University, <sup>4</sup>Fermi National Accelerator Laboratory, <sup>5</sup>NSF-Simons AI Institute for the Sky (SkAI)

_The 9th Annual Workshop for Machine Learning & the Physical Sciences (ML4PS), 2026_

[![Project Page](https://img.shields.io/badge/Project-Page-purple)](https://nubivlab.github.io/Blind-FlowSGS/)&nbsp;
[![Paper](https://img.shields.io/badge/Paper-OpenReview-8c1b13)](https://openreview.net/pdf?id=mJUQY9E9IC)&nbsp;
[![arXiv](https://img.shields.io/badge/arXiv-2611.28983-b31b1b.svg)](https://arxiv.org/abs/2611.28983)&nbsp;
[![LICENSE](https://img.shields.io/badge/License-MIT-blue)](./LICENSE)&nbsp;

Official code for [_Probabilistic Inversion of Strong Gravitational Lenses with Flow Matching Priors_](https://nubivlab.github.io/Blind-FlowSGS/).
This repository is built upon [FlowSGS](https://nubivlab.github.io/FlowSGS/).

![Blind-FlowSGS](figures/figure_teaser.png)


### Environment setup

The code requires a CUDA GPU: training and sampling run with `torchrun` on the NCCL backend.
Create a conda environment and install the dependencies with
```bash
conda create -n blind-flowsgs python=3.11 -y
conda activate blind-flowsgs
pip install -r requirements.txt
```
Install a [PyTorch](https://pytorch.org/get-started/locally/) build that matches your CUDA version
first if the default one does not.

### Data generation

Source galaxies are synthetic images from the IllustrisTNG TNG50-1 simulation, resampled to the 0.1 arcsec pixel scale of Euclid's VIS instrument at 64×64 pixels and normalized. Lensed observations are simulated with [Caustics](https://github.com/Ciela-Institute/caustics) using SIE lens mass parameters drawn from priors fitted to Euclid Q1 lens models, with i.i.d. Gaussian noise (σ = 0.1) and no PSF.

First, set `data_path` in [`configs/inverse_problem/image-sie_normalized.yaml`](configs/inverse_problem/image-sie_normalized.yaml)
to the directory where the data should be stored, and set `API_KEY` in [`download_tng_hsc.py`](download_tng_hsc.py)
to your own [TNG API key](https://www.tng-project.org/users/profile/). Then download the TNG50-1 galaxy images with
```bash
python download_tng_hsc.py inverse_problem=image-sie_normalized
```
To generate the dataset, use
```bash
python generate_data.py \
    inverse_problem=image-sie_normalized inverse_problem.operator.lens_light=false
```

### Training

1. Train the flow matching prior used by FlowSGS and Blind-FlowSGS:
```bash
torchrun --standalone --nproc_per_node=gpu train.py model=linear_ncsnpp_64 \
    inverse_problem=image-sie_normalized \
    pretrained_epochs=0 n_epochs=1000
```
Use `model=vp_ncsnpp_64` to train the diffusion prior for the diffusion-based baselines. To draw
unconditional samples from the trained prior, use
```bash
torchrun --standalone --nproc_per_node=gpu sample.py model=linear_ncsnpp_64 \
    inverse_problem=image-sie_normalized \
    sampler=flow \
    num_samples=4
```
For the diffusion prior, use `model=vp_ncsnpp_64 sampler=diffusion`.

The FlowSGS samplers regularize the KL diffusion coefficient (`sampler.interpolant_config.eta > 0`)
with the velocity loss of the trained flow prior. Compute it once per checkpoint with
```bash
python compute_velocity_loss.py model=linear_ncsnpp_64 inverse_problem=image-sie_normalized
```

2. Train the Meta Flow Map (MFM) used by FlowSGS (MFM) and Blind-FlowSGS (MFM),
warm-started from and distilled with the flow prior:
```bash
torchrun --standalone --nproc_per_node=gpu train.py model=linear-mfm_ncsnpp_64 \
    inverse_problem=image-sie_normalized \
    pretrained_epochs=0 n_epochs=500
```

### Inference

1. Source-only (non-blind) reconstruction with FlowSGS:
```bash
torchrun --standalone --nproc_per_node=gpu sample.py model=linear_ncsnpp_64 \
    inverse_problem=image-sie_normalized \
    inverse_problem.operator.lens_light=false inverse_problem.operator.non_blind=true \
    sampler=flowsgs sampler.lgvd_config.tau=0.1 sampler.interpolant_config.eta=3e-3 \
    num_samples=8
```
For FlowSGS (MFM), add `model@acc_model=linear-mfm_ncsnpp_64 sampler.accelerate=mfm`.

2. Joint source and lens (blind) reconstruction with Blind-FlowSGS (MFM):
```bash
torchrun --standalone --nproc_per_node=gpu sample.py model=linear_ncsnpp_64 \
    model@acc_model=linear-mfm_ncsnpp_64 \
    inverse_problem=image-sie_normalized inverse_problem.operator.lens_light=false \
    sampler=blind-flowsgs \
    num_samples=128
```
Each run draws 128 joint source and lens samples, then 7 more lens samples per source sample
with ULA, for 1,024 lens samples in total. For Blind-FlowSGS without the MFM, drop
`model@acc_model=...` and add `sampler.accelerate=null`.

3. Baselines. The non-blind baselines are `sampler=dps`, `pnp-dm` and `daps` with
`model=vp_ncsnpp_64`, and `sampler=pnp-flow`, `flowchef` and `flowdps` with
`model=linear_ncsnpp_64`. The blind baselines are `sampler=gibbs_ddrm` and `prism` with
`model=vp_ncsnpp_64`.

### Citation

```bibtex
@misc{li2026probabilisticinversionstronggravitational,
    title={Probabilistic Inversion of Strong Gravitational Lenses with Flow Matching Priors},
    author={Tianao Li and Jimena González and Xinfeng Xu and Aggelos K. Katsaggelos and Rebecca Willett and Aleksandra Ćiprijanović and Tjitske Starkenburg and Emma Alexander},
    year={2026},
    eprint={2611.28983},
    archivePrefix={arXiv},
    primaryClass={astro-ph.IM},
    url={https://arxiv.org/abs/2611.28983},
}
```

### Acknowledgements

We gratefully acknowledge the support of the [NSF-Simons AI Institute for the Sky (SkAI)](https://skai-institute.org) via grants NSF AST-2421845 and [Simons Foundation](https://www.simonsfoundation.org) MPS-AI-00010513. This material is based upon work supported by the U.S. National Science Foundation under Award No. 2542022. This research used the Delta advanced computing and data resource, which is supported by the National Science Foundation (award OAC 2005572) and the State of Illinois. Delta is a joint effort of the University of Illinois Urbana-Champaign and its National Center for Supercomputing Applications. This work was produced by Fermi Forward Discovery Group, LLC under Contract No. 89243024CSC000002 with the U.S. Department of Energy, Office of Science, Office of High Energy Physics. Publisher acknowledges the U.S. Government license to provide public access under the [DOE Public Access Plan](http://energy.gov/downloads/doe-public-access-plan). Any opinions, findings, and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the U.S. National Science Foundation. The authors would like to thank [Yu Sun](https://sunyumark.github.io/) for helpful discussions and 4 anonymous reviewers for helpful feedback.
