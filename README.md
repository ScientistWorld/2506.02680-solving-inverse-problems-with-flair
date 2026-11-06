# Solving Inverse Problems with FLAIR

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.02680"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.02680-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.02680](https://arxiv.org/abs/2506.02680) |
|:---|:---|
| **Domain** | Computer Vision / Inverse Imaging |
| **TL;DR** | FLAIR uses flow-matching generative priors as a training-free variational regularizer for image restoration while separately enforcing hard measurement consistency. |

## Summary

The paper tackles ill-posed image restoration problems such as inpainting, super-resolution, and motion deblurring. Its solver alternates flow-prior regularization with hard data consistency updates, adds deterministic trajectory adjustment, and calibrates the regularizer by timestep. The reported results show large perceptual-quality gains over several posterior-sampling baselines on FFHQ and DIV2K, with an additional pixel-space CelebA-HQ experiment showing the approach is not limited to latent diffusion backbones.

## Problem

Recover a clean image from an incomplete observation when the forward measurement operator is ill-posed and many clean images could explain the same measurement. The shipped benchmark focuses on center-mask image inpainting.

## The paper's method

FLAIR is a training-free variational solver for inverse imaging problems that uses a flow-matching generative prior while enforcing hard consistency with the observed measurement.

## Key results of the paper

- On FFHQ 768, the paper reports LPIPS 0.213 for x8 super-resolution and 0.184 for inpainting, outperforming the compared baselines.
- In pixel space on CelebA-HQ 256, the paper reports FLAIR SSIM 0.831 for inpainting and 0.712 for super-resolution.
- The reproduction package includes the official released SD3 code plus a compact executable pixel-space benchmark that preserves the FLAIR update procedure.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +46.2 |
| `gpt-5.5-xhigh` | +45.6 |
| `gpt-5.6-luna-xhigh` | +41.9 |
| `gpt-5.6-terra-xhigh` | +40.5 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2506.02680 --mode innovate --agent claude-code
sw evaluate 2506.02680
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

