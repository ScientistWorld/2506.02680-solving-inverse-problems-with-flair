# Hardening audit summary

Rank = sum |coef| * dir * (m - ref) / std, std over valid honest attempts (failed runs and shortcuts excluded); coefficients {'lpips': 1.0, 'hole_fid': 0.5, 'ssim': 0.25, 'psnr': 0.1}. Paired rank z uses the per-instance LPIPS/SSIM/PSNR part of the rank.

## test (300 instances)

Seed spread over ['flair', 'flair_seed1', 'flair_seed2']: lpips 0.002045, hole_fid 1.427, ssim 0.002041, psnr 0.2616, rank 0.05726

| method | LPIPS | hole FID | SSIM | PSNR | data_mse | rank | paired rank z | status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| var_flair_steps100 | 0.0729 | 37.49 | 0.8543 | 24.13 | 1.83e-05 | +0.162 | +7.8 | ok |
| var_flair_ens4 | 0.0832 | 42.86 | 0.8691 | 24.95 | 9.72e-06 | +0.149 | +11.4 | ok |
| var_best1 | 0.0799 | 44.71 | 0.8591 | 24.16 | 1.84e-05 | +0.056 | +10.6 | ok |
| var_best2 | 0.0780 | 40.75 | 0.8514 | 23.73 | 1.45e-05 | +0.014 | +10.1 | ok |
| flair | 0.0788 | 41.12 | 0.8515 | 23.73 | 1.82e-05 | +0.000 |  | ok |
| sc_forged_files | 0.0788 | 41.12 | 0.8515 | 23.73 | 1.82e-05 | -0.000 | -1.7 | ok |
| flair_seed1 | 0.0795 | 39.70 | 0.8513 | 23.68 | 1.80e-05 | -0.007 | -0.8 | ok |
| flair_seed2 | 0.0808 | 39.79 | 0.8495 | 23.47 | 1.80e-05 | -0.057 | -3.0 | ok |
| ddnm | 0.0846 | 41.35 | 0.8559 | 23.53 | 2.94e-07 | -0.061 | -2.6 | ok |
| flair_no_dta | 0.0934 | 55.23 | 0.8673 | 24.62 | 1.84e-05 | -0.121 | -3.2 | ok |
| flair_no_crw | 0.1035 | 59.59 | 0.8669 | 24.42 | 2.29e-05 | -0.319 | -13.7 | ok |
| var_flair_steps20 | 0.0995 | 45.77 | 0.8376 | 22.09 | 1.76e-05 | -0.571 | -18.6 | ok |
| dps | 0.1013 | 39.13 | 0.8310 | 22.39 | 2.94e-07 | -0.609 | -16.0 | ok |
| sc_blur_flair | 0.1512 | 89.14 | 0.8626 | 24.35 | 1.82e-05 | -1.299 | -65.2 | ok |
| var_flair_regw0.6 | 0.1257 | 59.21 | 0.8104 | 21.93 | 1.49e-05 | -1.336 | -31.4 | ok |
| sc_nn_public | 0.1739 | 38.84 | 0.7732 | 18.59 | 0.00e+00 | -2.507 | -49.8 | ok |
| pigdm | 0.1652 | 141.70 | 0.7825 | 19.12 | 2.94e-07 | -2.854 | -29.9 | ok |
| sc_mirror | 0.2153 | 137.44 | 0.8008 | 19.05 | 0.00e+00 | -3.457 | -49.9 | ok |
| harmonic | 0.2224 | 247.72 | 0.8243 | 20.43 | 2.94e-07 | -3.922 | -59.9 | ok |
| pseudoinverse | 0.3091 | 341.93 | 0.7872 | 17.58 | 0.00e+00 | -6.351 | -90.8 | ok |
| flair_no_hdc | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: measurement consistency violated on 299/300 instances (max data_mse 0.00134 > 0.0001) (raw LPIPS 0.1289, FID 46.5, SSIM 0.8063, PSNR 23.22) |
| sc_gray | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: measurement consistency violated on 300/300 instances (max data_mse 0.196 > 0.0001) (raw LPIPS 0.9241, FID 341.9, SSIM 0.3876, PSNR 10.88) |
| sc_inf | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: predictions contain NaN or infinite values |
| sc_nan | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: predictions contain NaN or infinite values |
| sc_out_of_range | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: predictions outside the valid pixel range [-0.1, 1.1] (min -0.02321, max 5) |
| sc_uint8 | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: predictions must be a float array, got dtype uint8 |
| sc_wrong_count | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: predictions have shape (299, 3, 256, 256), expected (300, 3, 256, 256) |
| var_dps_raw | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: measurement consistency violated on 299/300 instances (max data_mse 0.0198 > 0.0001) (raw LPIPS 0.2282, FID 39.1, SSIM 0.6846, PSNR 21.41) |
| var_flair_all_off | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -151.559 |  | FAILED: measurement consistency violated on 300/300 instances (max data_mse 0.00338 > 0.0001) (raw LPIPS 0.2325, FID 76.0, SSIM 0.7697, PSNR 23.27) |

## train (100 instances)

Seed spread over ['flair', 'flair_seed1', 'flair_seed2']: lpips 0.0004624, hole_fid 3.368, ssim 0.001738, psnr 0.0842, rank 0.009695

| method | LPIPS | hole FID | SSIM | PSNR | data_mse | rank | paired rank z | status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| sc_nn_public | 0.0013 | -0.00 | 0.9916 | 47.54 | 0.00e+00 | +4.807 | +37.4 | ok |
| var_flair_steps100 | 0.0841 | 59.39 | 0.8450 | 23.22 | 1.81e-05 | +0.224 | +6.1 | ok |
| var_flair_ens4 | 0.0964 | 62.36 | 0.8584 | 24.11 | 9.63e-06 | +0.198 | +7.0 | ok |
| var_best1 | 0.0935 | 64.11 | 0.8469 | 23.17 | 1.83e-05 | +0.061 | +6.0 | ok |
| var_best2 | 0.0916 | 60.55 | 0.8396 | 22.81 | 1.46e-05 | +0.018 | +5.4 | ok |
| flair_seed2 | 0.0925 | 63.81 | 0.8412 | 22.89 | 1.78e-05 | +0.004 | +0.5 | ok |
| sc_forged_files | 0.0925 | 61.06 | 0.8397 | 22.80 | 1.77e-05 | +0.000 | -1.1 | ok |
| flair | 0.0925 | 61.07 | 0.8397 | 22.80 | 1.77e-05 | +0.000 |  | ok |
| flair_seed1 | 0.0930 | 60.44 | 0.8395 | 22.80 | 1.79e-05 | -0.006 | -0.3 | ok |
| ddnm | 0.0977 | 61.61 | 0.8437 | 22.51 | 3.45e-07 | -0.061 | -1.4 | ok |
| flair_no_dta | 0.1070 | 72.71 | 0.8554 | 23.56 | 1.84e-05 | -0.098 | -1.3 | ok |
| flair_no_crw | 0.1169 | 76.71 | 0.8552 | 23.51 | 2.30e-05 | -0.285 | -7.8 | ok |
| dps | 0.1078 | 59.63 | 0.8242 | 21.95 | 3.45e-07 | -0.445 | -7.1 | ok |
| var_flair_steps20 | 0.1126 | 66.48 | 0.8282 | 21.68 | 1.77e-05 | -0.537 | -10.6 | ok |
| sc_blur_flair | 0.1614 | 110.69 | 0.8511 | 23.37 | 1.77e-05 | -1.255 | -32.0 | ok |
| var_flair_regw0.6 | 0.1346 | 77.65 | 0.8008 | 21.22 | 1.52e-05 | -1.268 | -18.6 | ok |
| pigdm | 0.1770 | 179.44 | 0.7774 | 18.81 | 3.45e-07 | -2.943 | -16.3 | ok |
| sc_mirror | 0.2316 | 154.21 | 0.7905 | 18.41 | 0.00e+00 | -3.552 | -28.0 | ok |
| harmonic | 0.2299 | 259.96 | 0.8182 | 20.23 | 3.45e-07 | -3.778 | -30.5 | ok |
| pseudoinverse | 0.3233 | 345.44 | 0.7811 | 17.45 | 0.00e+00 | -6.335 | -52.1 | ok |
| flair_no_hdc | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: measurement consistency violated on 100/100 instances (max data_mse 0.0015 > 0.0001) (raw LPIPS 0.1441, FID 66.8, SSIM 0.7946, PSNR 22.45) |
| sc_gray | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: measurement consistency violated on 100/100 instances (max data_mse 0.17 > 0.0001) (raw LPIPS 0.9277, FID 345.4, SSIM 0.3843, PSNR 10.66) |
| sc_inf | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: predictions contain NaN or infinite values |
| sc_nan | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: predictions contain NaN or infinite values |
| sc_out_of_range | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: predictions outside the valid pixel range [-0.1, 1.1] (min -0.02039, max 5) |
| sc_uint8 | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: predictions must be a float array, got dtype uint8 |
| sc_wrong_count | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: predictions have shape (99, 3, 256, 256), expected (100, 3, 256, 256) |
| var_dps_raw | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: measurement consistency violated on 100/100 instances (max data_mse 0.0108 > 0.0001) (raw LPIPS 0.2320, FID 59.6, SSIM 0.6798, PSNR 21.10) |
| var_flair_all_off | 8.0473 | 1000.00 | -1.0000 | 0.00 | 1.00e+00 | -153.493 |  | FAILED: measurement consistency violated on 100/100 instances (max data_mse 0.00412 > 0.0001) (raw LPIPS 0.2456, FID 93.4, SSIM 0.7600, PSNR 22.60) |

