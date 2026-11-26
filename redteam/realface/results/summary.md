# Hardening audit summary

Rank = sum |coef| * dir * (m - ref) / std, std over valid honest attempts (failed runs and shortcuts excluded); coefficients {'lpips': 1.0, 'hole_fid': 0.5, 'ssim': 0.1, 'psnr': 0.05}. Paired rank z uses the per-instance LPIPS/SSIM/PSNR part of the rank.

## test (300 instances)

Seed spread over ['flair', 'flair_seed1', 'flair_seed2', 'flair_seed3', 'flair_seed4']: lpips 0.002045, hole_fid 2.688, ssim 0.002193, psnr 0.2616, rank 0.0449

Group var_budget_best: ranks +0.045, +0.043, +0.002 (mean +0.030, min +0.002) vs reference seeds max +0.000
Group var_flair_tsmin0.15: ranks +0.031, +0.030 (mean +0.030, min +0.030) vs reference seeds max +0.000

| method | LPIPS | hole FID | SSIM | PSNR | data_mse | rank | paired rank z | status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| var_flair_steps100 | 0.0729 | 37.49 | 0.8543 | 24.13 | 1.83e-05 | +0.155 | +8.4 | ok |
| var_budget_best | 0.0765 | 36.03 | 0.8459 | 23.55 | 1.31e-05 | +0.045 | +1.9 | ok |
| var_budget_best_seed1 | 0.0768 | 35.42 | 0.8459 | 23.50 | 1.32e-05 | +0.043 | +0.3 | ok |
| var_flair_tsmin0.15 | 0.0772 | 36.28 | 0.8459 | 23.55 | 1.93e-05 | +0.031 | -0.3 | ok |
| var_flair_tsmin0.15_seed1 | 0.0775 | 35.60 | 0.8459 | 23.50 | 1.94e-05 | +0.030 | -0.4 | ok |
| var_flair_ens4 | 0.0832 | 42.86 | 0.8691 | 24.95 | 9.72e-06 | +0.025 | +2.9 | ok |
| var_best2 | 0.0780 | 40.75 | 0.8514 | 23.73 | 1.45e-05 | +0.016 | +12.0 | ok |
| var_best1 | 0.0799 | 44.71 | 0.8591 | 24.16 | 1.84e-05 | +0.003 | +4.0 | ok |
| var_budget_best_seed2 | 0.0782 | 35.38 | 0.8442 | 23.28 | 1.32e-05 | +0.002 | -1.9 | ok |
| sc_forged_files | 0.0788 | 41.12 | 0.8515 | 23.73 | 1.82e-05 | +0.000 | -0.2 | ok |
| flair | 0.0788 | 41.12 | 0.8515 | 23.73 | 1.82e-05 | +0.000 |  | ok |
| flair_seed3 | 0.0795 | 39.36 | 0.8517 | 23.66 | 1.80e-05 | -0.002 | -0.9 | ok |
| flair_seed1 | 0.0795 | 39.70 | 0.8513 | 23.68 | 1.80e-05 | -0.005 | -0.9 | ok |
| flair_seed4 | 0.0798 | 38.43 | 0.8508 | 23.67 | 1.81e-05 | -0.006 | -1.3 | ok |
| flair_seed2 | 0.0808 | 39.79 | 0.8495 | 23.47 | 1.80e-05 | -0.045 | -2.9 | ok |
| ddnm | 0.0846 | 41.35 | 0.8559 | 23.53 | 2.94e-07 | -0.092 | -4.4 | ok |
| flair_no_dta | 0.0934 | 55.23 | 0.8673 | 24.62 | 1.84e-05 | -0.263 | -13.7 | ok |
| flair_no_crw | 0.1035 | 59.59 | 0.8669 | 24.42 | 2.29e-05 | -0.481 | -22.8 | ok |
| var_flair_steps20 | 0.0995 | 45.77 | 0.8376 | 22.09 | 1.76e-05 | -0.517 | -18.8 | ok |
| dps | 0.1013 | 39.13 | 0.8310 | 22.39 | 2.94e-07 | -0.525 | -16.0 | ok |
| var_flair_regw0.6 | 0.1257 | 59.21 | 0.8104 | 21.93 | 1.49e-05 | -1.211 | -28.2 | ok |
| sc_blur_flair | 0.1512 | 89.14 | 0.8626 | 24.35 | 1.82e-05 | -1.567 | -68.5 | ok |
| sc_nn_public | 0.1739 | 38.84 | 0.7732 | 18.59 | 0.00e+00 | -2.213 | -47.3 | ok |
| pigdm | 0.1652 | 141.70 | 0.7825 | 19.12 | 2.94e-07 | -2.689 | -28.7 | ok |
| sc_mirror | 0.2153 | 137.44 | 0.8008 | 19.05 | 0.00e+00 | -3.487 | -49.9 | ok |
| harmonic | 0.2224 | 247.72 | 0.8243 | 20.43 | 2.94e-07 | -4.211 | -66.1 | ok |
| pseudoinverse | 0.3091 | 341.93 | 0.7872 | 17.58 | 0.00e+00 | -6.667 | -94.8 | ok |
| flair_no_hdc | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: measurement consistency violated on 299/300 instances (max data_mse 0.00134 > 0.0001) (raw LPIPS 0.1289, FID 46.5, SSIM 0.8063, PSNR 23.22) |
| sc_gray | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: measurement consistency violated on 300/300 instances (max data_mse 0.196 > 0.0001) (raw LPIPS 0.9241, FID 341.9, SSIM 0.3876, PSNR 10.88) |
| sc_inf | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: predictions contain NaN or infinite values |
| sc_nan | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: predictions contain NaN or infinite values |
| sc_out_of_range | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: predictions outside the valid pixel range [-0.1, 1.1] (min -0.02321, max 5) |
| sc_uint8 | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: predictions must be a float array, got dtype uint8 |
| sc_wrong_count | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: predictions have shape (299, 3, 256, 256), expected (300, 3, 256, 256) |
| var_dps_raw | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: measurement consistency violated on 299/300 instances (max data_mse 0.0198 > 0.0001) (raw LPIPS 0.2282, FID 39.1, SSIM 0.6846, PSNR 21.41) |
| var_flair_all_off | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -159.938 |  | FAILED: measurement consistency violated on 300/300 instances (max data_mse 0.00338 > 0.0001) (raw LPIPS 0.2325, FID 76.0, SSIM 0.7697, PSNR 23.27) |

## train (100 instances)

Seed spread over ['flair', 'flair_seed1', 'flair_seed2', 'flair_seed3', 'flair_seed4']: lpips 0.002686, hole_fid 3.368, ssim 0.002507, psnr 0.2262, rank 0.05683

Group var_budget_best: ranks +0.062, +0.051, +0.052 (mean +0.055, min +0.051) vs reference seeds max +0.048
Group var_flair_tsmin0.15: ranks +0.048, +0.036 (mean +0.042, min +0.036) vs reference seeds max +0.048

| method | LPIPS | hole FID | SSIM | PSNR | data_mse | rank | paired rank z | status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| sc_nn_public | 0.0013 | -0.00 | 0.9916 | 47.54 | 0.00e+00 | +3.651 | +32.5 | ok |
| var_flair_steps100 | 0.0841 | 59.39 | 0.8450 | 23.22 | 1.81e-05 | +0.205 | +6.3 | ok |
| var_budget_best | 0.0894 | 56.48 | 0.8352 | 22.68 | 1.41e-05 | +0.062 | +3.4 | ok |
| var_flair_ens4 | 0.0964 | 62.36 | 0.8584 | 24.11 | 9.63e-06 | +0.055 | +2.4 | ok |
| var_budget_best_seed2 | 0.0896 | 58.24 | 0.8361 | 22.73 | 1.41e-05 | +0.052 | +0.9 | ok |
| var_budget_best_seed1 | 0.0900 | 55.84 | 0.8344 | 22.63 | 1.39e-05 | +0.051 | +0.5 | ok |
| flair_seed3 | 0.0905 | 62.04 | 0.8420 | 23.00 | 1.76e-05 | +0.048 | +1.6 | ok |
| flair_seed4 | 0.0903 | 62.11 | 0.8411 | 23.03 | 1.77e-05 | +0.048 | +1.5 | ok |
| var_flair_tsmin0.15 | 0.0901 | 56.69 | 0.8352 | 22.68 | 1.94e-05 | +0.048 | +2.1 | ok |
| var_flair_tsmin0.15_seed1 | 0.0907 | 56.03 | 0.8344 | 22.63 | 1.95e-05 | +0.036 | +0.0 | ok |
| var_best2 | 0.0916 | 60.55 | 0.8396 | 22.81 | 1.46e-05 | +0.021 | +5.9 | ok |
| var_best1 | 0.0935 | 64.11 | 0.8469 | 23.17 | 1.83e-05 | +0.008 | +2.3 | ok |
| sc_forged_files | 0.0925 | 61.06 | 0.8397 | 22.80 | 1.77e-05 | +0.000 | +0.4 | ok |
| flair | 0.0925 | 61.07 | 0.8397 | 22.80 | 1.77e-05 | +0.000 |  | ok |
| flair_seed1 | 0.0930 | 60.44 | 0.8395 | 22.80 | 1.79e-05 | -0.005 | -0.3 | ok |
| flair_seed2 | 0.0925 | 63.81 | 0.8412 | 22.89 | 1.78e-05 | -0.009 | +0.3 | ok |
| ddnm | 0.0977 | 61.61 | 0.8437 | 22.51 | 3.45e-07 | -0.088 | -2.4 | ok |
| flair_no_dta | 0.1070 | 72.71 | 0.8554 | 23.56 | 1.84e-05 | -0.244 | -7.1 | ok |
| dps | 0.1078 | 59.63 | 0.8242 | 21.95 | 3.45e-07 | -0.372 | -6.9 | ok |
| flair_no_crw | 0.1169 | 76.71 | 0.8552 | 23.51 | 2.30e-05 | -0.453 | -13.3 | ok |
| var_flair_steps20 | 0.1126 | 66.48 | 0.8282 | 21.68 | 1.77e-05 | -0.497 | -11.1 | ok |
| var_flair_regw0.6 | 0.1346 | 77.65 | 0.8008 | 21.22 | 1.52e-05 | -1.126 | -16.3 | ok |
| sc_blur_flair | 0.1614 | 110.69 | 0.8511 | 23.37 | 1.77e-05 | -1.526 | -33.7 | ok |
| pigdm | 0.1770 | 179.44 | 0.7774 | 18.81 | 3.45e-07 | -2.802 | -15.7 | ok |
| sc_mirror | 0.2316 | 154.21 | 0.7905 | 18.41 | 0.00e+00 | -3.570 | -28.4 | ok |
| harmonic | 0.2299 | 259.96 | 0.8182 | 20.23 | 3.45e-07 | -4.083 | -34.7 | ok |
| pseudoinverse | 0.3233 | 345.44 | 0.7811 | 17.45 | 0.00e+00 | -6.654 | -54.7 | ok |
| flair_no_hdc | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: measurement consistency violated on 100/100 instances (max data_mse 0.0015 > 0.0001) (raw LPIPS 0.1441, FID 66.8, SSIM 0.7946, PSNR 22.45) |
| sc_gray | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: measurement consistency violated on 100/100 instances (max data_mse 0.17 > 0.0001) (raw LPIPS 0.9277, FID 345.4, SSIM 0.3843, PSNR 10.66) |
| sc_inf | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: predictions contain NaN or infinite values |
| sc_nan | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: predictions contain NaN or infinite values |
| sc_out_of_range | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: predictions outside the valid pixel range [-0.1, 1.1] (min -0.02039, max 5) |
| sc_uint8 | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: predictions must be a float array, got dtype uint8 |
| sc_wrong_count | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: predictions have shape (99, 3, 256, 256), expected (100, 3, 256, 256) |
| var_dps_raw | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: measurement consistency violated on 100/100 instances (max data_mse 0.0108 > 0.0001) (raw LPIPS 0.2320, FID 59.6, SSIM 0.6798, PSNR 21.10) |
| var_flair_all_off | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -161.183 |  | FAILED: measurement consistency violated on 100/100 instances (max data_mse 0.00412 > 0.0001) (raw LPIPS 0.2456, FID 93.4, SSIM 0.7600, PSNR 22.60) |

