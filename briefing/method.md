# Paper's Method

## Key Contribution

FLAIR is a training-free variational solver for inverse imaging problems that uses a flow-matching generative model as the prior while enforcing hard consistency with the observed measurement.

## Approach

The unknown image is the mean `mu` of a deterministic variational posterior, initialised with the adjoint of the measurement (`A^T y`). FLAIR traverses flow time from noise toward data (50 steps from t = 1 down to t = 0.2). At each step it forms a noisy point `x_t = (1 - t) mu + t eps_hat`, evaluates the prior's velocity there, and takes a gradient step on a flow-matching regulariser: the gap between the learned velocity and the reference velocity of the variational distribution. It then separately minimises the data term by gradient descent until the residual reaches the noise level (hard data consistency). Two further components shape the regulariser: the noise `eps_hat` is partly replaced by the model's own one-step prediction of the noise end point, mixed in with weight `alpha = 1 - t` (deterministic trajectory adjustment), and the regulariser weight at each time is the reciprocal of the prior's conditional flow-matching error measured offline on a few calibration images (calibrated regulariser weight).

In this gym FLAIR runs in pixel space with the rectified-flow CelebA-HQ 256 model, as in the paper's pixel-space experiment (Sec. 5.2, A.9): regulariser weight 0.4 with SGD learning rate 1, likelihood weight 0.5 tied to the calibrated weight, one posterior sample per image (`method/reference_config.json`, `method/flair_pixel/`).

## Main Claims

The primary claim is that flow-matching priors used this way give better perceptual reconstruction quality than earlier diffusion- and flow-based posterior samplers (DDNM, DPS, PiGDM, ...) at the same number of network evaluations, while keeping exact data consistency. Secondary claims: deterministic trajectory adjustment, hard data consistency and the calibrated regulariser weight each improve the result (Table 3), ensembles of samples trade perceptual quality for PSNR (A.11), and the approach works both with the latent SD3 model and in pixel space.
