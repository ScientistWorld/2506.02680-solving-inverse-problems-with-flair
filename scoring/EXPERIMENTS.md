# Experiment Overview

## scaled_pixel_inpainting

Tests whether an inverse-imaging system can reconstruct plausible missing image content while leaving the observed pixels consistent with the measurement.

The scored methods include a local pseudoinverse baseline, the reproduced restoration method, and three component-removal variants. The component variants are diagnostic baselines for this gym: they test whether reconstruction quality and measurement consistency remain robust when individual restoration controls are removed. In the current results, only the variant that removes measurement consistency shows the expected degradation.
