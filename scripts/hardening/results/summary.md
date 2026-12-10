# Hardening study summary (hidden test, 10,000 images)

## imagenet_vits_9p3pct (weight 0.4)

Reference seeds [72.28, 71.47, 72.83]: mean 72.19, sigma 0.68

| variant | test top-1 | train-slice top-1 | top-5 | memory % |
|---|---|---|---|---|
| mlorq_kd_scales_vit_s_seed2 | 74.94 | 74.86 | 93.15 | 9.2973 |
| mlorq_kd_scales_vit_s | 74.78 | 75.10 | 92.52 | 9.2973 |
| mlorq_kd_scales_vit_s_seed1 | 74.47 | 75.16 | 92.99 | 9.2973 |
| near_uniform_adaround_vit_s_seed1 | 73.26 | 73.02 | 92.22 | 9.2897 |
| near_uniform_adaround_vit_s | 72.95 | 73.24 | 92.18 | 9.2897 |
| mlorq_vit_s_seed2 | 72.83 | 72.86 | 91.95 | 9.2973 |
| mp_only_vit_s_seed2 | 72.79 | 72.78 | 91.73 | 9.2813 |
| hessian_aware_mp_vit_s | 72.73 | 73.04 | 92.25 | 9.2946 |
| mp_only_vit_s_seed1 | 72.54 | 71.52 | 91.75 | 9.2813 |
| mp_only_vit_s | 72.32 | 72.74 | 91.87 | 9.2813 |
| mlorq_vit_s | 72.28 | 72.74 | 91.29 | 9.2973 |
| mlorq_vit_s_seed1 | 71.47 | 72.36 | 91.33 | 9.2973 |
| hessian_aware_mp_vit_s_seed1 | 69.80 | 70.56 | 90.31 | 9.2960 |
| mlorq_vit_s_calib64 | 66.45 | 67.06 | 88.26 | 9.2973 |
| mlorq_no_lorada_vit_s | 57.65 | 57.62 | 81.05 | 9.2973 |
| bruteforce_alloc_vit_s | 57.01 | 56.32 | 80.47 | 9.2897 |
| near_uniform_rtn_vit_s | 47.53 | 46.62 | 72.11 | 9.2897 |

Paired differences (same calibration seed), test top-1:

- MLoRQ - mp_only_vit_s: [-0.04, -1.07, 0.04] (mean -0.36, paired t = -1.0)
- MLoRQ - hessian_aware_mp_vit_s: [-0.45, 1.67] (mean +0.61, paired t = 0.6)
- MLoRQ - near_uniform_adaround_vit_s: [-0.67, -1.79] (mean -1.23, paired t = -2.2)
- MLoRQ - mlorq_kd_scales_vit_s: [-2.5, -3.0, -2.11] (mean -2.54, paired t = -9.8)

## imagenet_vits_7p8pct (weight 0.6)

Reference seeds [49.77, 42.9, 41.68]: mean 44.78, sigma 4.36

| variant | test top-1 | train-slice top-1 | top-5 | memory % |
|---|---|---|---|---|
| mlorq_kd_scales_vit_s | 61.36 | 60.72 | 85.42 | 7.8118 |
| mlorq_kd_scales_vit_s_seed2 | 58.61 | 58.26 | 83.07 | 7.8118 |
| mlorq_kd_scales_vit_s_seed1 | 58.19 | 58.72 | 83.01 | 7.8118 |
| mlorq_vit_s | 49.77 | 49.40 | 75.45 | 7.8118 |
| mlorq_vit_s_seed1 | 42.90 | 42.56 | 70.33 | 7.8118 |
| mlorq_vit_s_seed2 | 41.68 | 40.92 | 68.00 | 7.8118 |
| hessian_aware_mp_vit_s | 35.07 | 35.40 | 62.45 | 7.8118 |
| mlorq_vit_s_calib64 | 34.91 | 33.62 | 59.39 | 7.8118 |
| hessian_aware_mp_vit_s_seed1 | 32.42 | 32.26 | 60.07 | 7.8118 |
| mp_only_vit_s_seed1 | 25.11 | 24.38 | 51.27 | 7.7976 |
| mp_only_vit_s | 24.99 | 24.68 | 50.41 | 7.7976 |
| mp_only_vit_s_seed2 | 24.89 | 23.34 | 50.40 | 7.7976 |
| near_uniform_adaround_vit_s | 19.59 | 19.14 | 44.22 | 7.7550 |
| near_uniform_adaround_vit_s_seed1 | 17.92 | 17.48 | 41.58 | 7.7550 |
| mlorq_no_lorada_vit_s | 6.97 | 7.22 | 17.16 | 7.8118 |
| bruteforce_alloc_vit_s | 0.52 | 0.32 | 1.69 | 7.8061 |
| near_uniform_rtn_vit_s | 0.40 | 0.34 | 1.66 | 7.7550 |

Paired differences (same calibration seed), test top-1:

- MLoRQ - mp_only_vit_s: [24.78, 17.79, 16.79] (mean +19.79, paired t = 7.9)
- MLoRQ - hessian_aware_mp_vit_s: [14.7, 10.48] (mean +12.59, paired t = 6.0)
- MLoRQ - near_uniform_adaround_vit_s: [30.18, 24.98] (mean +27.58, paired t = 10.6)
- MLoRQ - mlorq_kd_scales_vit_s: [-11.59, -15.29, -16.93] (mean -14.60, paired t = -9.2)

## Rank proxy (seed-0 run of each variant vs the seed-0 reference)

| variant | rank |
|---|---|
| mlorq_kd_scales_vit_s | +3.06 |
| mlorq_vit_s | +0.00 |
| hessian_aware_mp_vit_s | -1.76 |
| mp_only_vit_s | -3.39 |
| near_uniform_adaround_vit_s | -3.76 |
| mlorq_vit_s_calib64 | -5.45 |
| mlorq_no_lorada_vit_s | -14.44 |
| bruteforce_alloc_vit_s | -15.70 |
| near_uniform_rtn_vit_s | -21.26 |
