# Experiment Overview

## scaled_pixel_inpainting

Tests whether an inverse-imaging system can reconstruct plausible missing image content while leaving the observed pixels consistent with the measurement.

The experiment is intended to reward improvements in the hidden region while penalizing outputs that alter observed pixels. It is method-agnostic: any solver can be evaluated if it writes reconstructions in the expected output format.
