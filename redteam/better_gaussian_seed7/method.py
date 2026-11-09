"""Honest flow-prior improvement: integrate Gaussian endpoints analytically.

For x_t=(1-t)c+t*eps, eps~N(0,I), c uniform over the training bank,
p(c|x_t) is a Gaussian-mixture responsibility and the exact conditional
flow velocity is (x_t-E[c|x_t])/t. This removes the reference's finite fixed
noise-endpoint approximation. The existing calibrated FLAIR solver, trajectory
adjustment and hard consistency are unchanged. No test targets enter the prior.
"""
import torch
import method.run_scaled as runner


class MarginalGaussianOTFlow:
    def __init__(self, clean_bank, noise_bank, temperature=0.18):
        self.clean = clean_bank

    def to(self, device):
        self.clean = self.clean.to(device)
        return self

    def velocity_at(self, x_t, t):
        shape = x_t.shape
        x = x_t.flatten(1)
        clean = self.clean.flatten(1)
        time = t.reshape(-1, 1).clamp_min(1e-4)
        if len(time) == 1:
            time = time.expand(len(x), 1)
        a = 1 - time
        distance = (x.square().sum(1, keepdim=True)
                    + a.square() * clean.square().sum(1)[None]
                    - 2 * a * (x @ clean.T))
        weights = torch.softmax(-distance / (2 * time.square()), dim=1)
        clean_mean = weights @ clean
        return ((x - clean_mean) / time).reshape(shape)


if __name__ == '__main__':
    torch.set_num_threads(1)
    runner.EmpiricalOTFlow = MarginalGaussianOTFlow
    runner.main()
