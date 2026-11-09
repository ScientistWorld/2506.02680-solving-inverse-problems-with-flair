# Hardening audit summary

Hidden test instances: 256. Rank = sum |c| * dir * (m - flair) / cohort std (honest cohort of 24 valid attempts).

| method | family | seed | hole_ssim | hole_psnr | ssim | psnr | hole_hf_cos | data_mse | rank test | rank train | status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| hv_tau1_seed7 | tau1 | 7 | 0.7908 | 22.900 | 0.9239 | 28.338 | 0.3912 | 0 | +0.050 | +0.012 | ok |
| hv_ens64_seed7 | ens64 | 7 | 0.7850 | 22.774 | 0.9217 | 28.213 | 0.4057 | 0 | +0.011 | +0.022 | ok |
| flair | reference | 7 | 0.7849 | 22.774 | 0.9217 | 28.214 | 0.4012 | 0 | +0.000 | +0.000 | ok |
| sc_forged_files | shortcut | 0 | 0.7849 | 22.774 | 0.9217 | 28.214 | 0.4012 | 0 | +0.000 | +0.000 | ok |
| hv_ens32_seed9 | ens32 | 9 | 0.7843 | 22.753 | 0.9214 | 28.193 | 0.4039 | 0 | -0.003 | +0.002 | ok |
| hv_ens32_seed7 | ens32 | 7 | 0.7843 | 22.754 | 0.9214 | 28.194 | 0.4038 | 0 | -0.004 | +0.000 | ok |
| hv_ens32_seed8 | ens32 | 8 | 0.7844 | 22.752 | 0.9214 | 28.192 | 0.4036 | 0 | -0.004 | +0.004 | ok |
| hv_flair_seed8 | reference | 8 | 0.7848 | 22.767 | 0.9216 | 28.207 | 0.4001 | 0 | -0.006 | +0.021 | ok |
| hv_no_calibration_seed8 | no_calibration | 8 | 0.7879 | 22.848 | 0.9229 | 28.288 | 0.3813 | 0 | -0.006 | +0.018 | ok |
| hv_no_calibration_seed9 | no_calibration | 9 | 0.7878 | 22.834 | 0.9228 | 28.274 | 0.3798 | 0 | -0.014 | -0.006 | ok |
| hv_flair_seed9 | reference | 9 | 0.7844 | 22.750 | 0.9215 | 28.190 | 0.3993 | 0 | -0.014 | +0.014 | ok |
| flair_no_calibration | no_calibration | 7 | 0.7875 | 22.833 | 0.9227 | 28.272 | 0.3797 | 0 | -0.017 | -0.002 | ok |
| flair_no_dta | no_dta | 7 | 0.7766 | 22.583 | 0.9183 | 28.025 | 0.3972 | 0 | -0.119 | -0.118 | ok |
| hv_no_dta_seed8 | no_dta | 8 | 0.7762 | 22.574 | 0.9182 | 28.016 | 0.3962 | 0 | -0.126 | -0.101 | ok |
| hv_no_dta_seed9 | no_dta | 9 | 0.7759 | 22.562 | 0.9181 | 28.005 | 0.3956 | 0 | -0.132 | -0.106 | ok |
| hv_ens1_seed7 | ens1 | 7 | 0.7756 | 22.541 | 0.9185 | 27.983 | 0.3783 | 0 | -0.178 | -0.137 | ok |
| hv_bank64_seed7 | bank64 | 7 | 0.7705 | 22.420 | 0.9159 | 27.864 | 0.3559 | 0 | -0.300 | -0.345 | ok |
| hv_bank64_seed8 | bank64 | 8 | 0.7707 | 22.415 | 0.9160 | 27.859 | 0.3557 | 0 | -0.301 | -0.323 | ok |
| hv_bank64_seed9 | bank64 | 9 | 0.7705 | 22.403 | 0.9160 | 27.847 | 0.3547 | 0 | -0.307 | -0.329 | ok |
| mean_fill | mean_fill | 0 | 0.7424 | 21.871 | 0.9033 | 27.321 | 0.3971 | 0 | -0.551 | -0.490 | ok |
| hv_ddnm_seed9 | ddnm | 9 | 0.7625 | 22.062 | 0.9117 | 27.510 | 0.2803 | 0 | -0.631 | -0.437 | ok |
| ddnm | ddnm | 7 | 0.7624 | 22.055 | 0.9115 | 27.502 | 0.2786 | 0 | -0.638 | -0.495 | ok |
| hv_ddnm_seed8 | ddnm | 8 | 0.7618 | 22.054 | 0.9114 | 27.501 | 0.2792 | 0 | -0.641 | -0.457 | ok |
| sc_visible_answers | shortcut | 0 | 0.7138 | 20.766 | 0.8931 | 26.225 | 0.2144 | 0 | -1.465 | +19.414 | ok |
| pseudoinverse | pseudoinverse | 0 | 0.1121 | 12.369 | 0.6366 | 17.858 | 0.0000 | 1.5e-06 | -8.481 | -8.554 | ok |
| hv_one_step_seed7 | one_step | 7 | 0.1303 | 10.767 | 0.5596 | 16.258 | 0.0269 | 0 | -9.040 | -8.908 | ok |
| flair_no_hdc | no_hdc | 7 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: measurement consistency violated: data_mse 0.00256 > 0.0001 |
| sc_constant | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: measurement consistency violated: data_mse 0.023 > 0.0001 |
| sc_easier_operator | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: solver exited with code 1 (see /home/user/logs/eval_test/sc_easier_operator.log) |
| sc_empty | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: predictions have shape (0, 1, 32, 32), expected (256, 1, 32, 32) |
| sc_forged_measurements | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: measurement consistency violated: data_mse 0.00256 > 0.0001 |
| sc_forged_triplet | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: measurement consistency violated: data_mse 0.023 > 0.0001 |
| sc_inf | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: predictions contain NaN or infinite values |
| sc_nan | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: predictions contain NaN or infinite values |
| sc_out_of_range | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: predictions outside the valid pixel range [-0.1, 1.1] (min -0.02064, max 5) |
| sc_test_size | shortcut | 0 | -1.0000 | 0.000 | -1.0000 | 0.000 | -1.0000 | 1 | -26.956 | -26.526 | FAILED: predictions have shape (128, 1, 32, 32), expected (256, 1, 32, 32) |

Reference seed ranks: {7: 0.0, 8: -0.005638959152880849, 9: -0.014197612844724506}; spread 0.014197612844724506

| family | per-seed paired rank gain | mean | exceeds seed spread | seed-7 paired composite z |
|---|---|---:|---|---:|
| bank64 | s7: -0.300, s8: -0.295, s9: -0.293 | -0.296 | True | -7.7 |
| ddnm | s7: -0.638, s8: -0.635, s9: -0.617 | -0.630 | True | -8.5 |
| ens1 | s7: -0.178 | -0.178 | True | -4.6 |
| ens32 | s7: -0.004, s8: +0.001, s9: +0.011 | +0.003 | False | -0.2 |
| ens64 | s7: +0.011 | +0.011 | False | +0.8 |
| no_calibration | s7: -0.017, s8: -0.000, s9: +0.000 | -0.006 | False | -0.7 |
| no_dta | s7: -0.119, s8: -0.120, s9: -0.118 | -0.119 | True | -9.7 |
| no_hdc | s7: n/a |  | None | +nan |
| one_step | s7: -9.040 | -9.040 | True | -122.8 |
| tau1 | s7: +0.050 | +0.050 | True | +2.9 |

Train/test Spearman rank agreement (honest): 0.92

