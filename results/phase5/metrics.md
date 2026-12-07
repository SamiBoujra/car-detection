# Phase 5 results

1950 test images (10 per class, clean subset), 640 px working resolution. Accuracy in %. Clean accuracy: A  YOLO11s 92.77, B  ViT-B/16 92.05, D  fusion 94.36, E  adaptive 93.90.

Mean accuracy over the 5 severities (relative to clean in brackets); ECE and the ViT share of E are means over severities.

| degradation | family | A YOLO | B ViT | D fusion | E adaptive | E: share to ViT | ECE A | ECE B | AUROC conf. A | AUROC conf. B |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| defocus | optical | 79.3 (0.86) | 85.7 (0.93) | 87.3 (0.92) | 86.5 (0.92) | 27 % | 5.9 | 2.6 | 0.88 | 0.87 |
| gaussian_psf | optical | 73.3 (0.79) | 82.0 (0.89) | 81.9 (0.87) | 81.0 (0.86) | 32 % | 8.6 | 3.4 | 0.87 | 0.85 |
| motion_blur | optical | 69.5 (0.75) | 82.6 (0.90) | 83.2 (0.88) | 82.0 (0.87) | 39 % | 8.1 | 2.6 | 0.86 | 0.87 |
| resolution | optical | 68.1 (0.73) | 80.3 (0.87) | 78.3 (0.83) | 77.1 (0.82) | 37 % | 11.4 | 2.7 | 0.85 | 0.86 |
| chromatic_aberration | optical | 92.2 (0.99) | 91.1 (0.99) | 94.3 (1.00) | 93.9 (1.00) | 11 % | 2.1 | 1.9 | 0.91 | 0.87 |
| vignetting | optical | 92.6 (1.00) | 92.0 (1.00) | 94.4 (1.00) | 93.9 (1.00) | 10 % | 1.8 | 2.4 | 0.91 | 0.86 |
| shot_noise | sensor | 80.2 (0.86) | 91.6 (1.00) | 91.9 (0.97) | 90.6 (0.97) | 25 % | 5.1 | 2.3 | 0.90 | 0.86 |
| read_noise | sensor | 87.2 (0.94) | 91.5 (0.99) | 93.0 (0.99) | 92.1 (0.98) | 18 % | 2.9 | 2.1 | 0.90 | 0.86 |
| low_light | sensor | 46.5 (0.50) | 84.0 (0.91) | 80.5 (0.85) | 79.2 (0.84) | 58 % | 8.8 | 3.2 | 0.81 | 0.86 |
| overexposure | sensor | 89.9 (0.97) | 89.7 (0.97) | 92.8 (0.98) | 92.4 (0.98) | 14 % | 2.5 | 2.4 | 0.90 | 0.87 |
| underexposure | sensor | 91.1 (0.98) | 90.3 (0.98) | 93.8 (0.99) | 93.3 (0.99) | 13 % | 2.1 | 2.4 | 0.92 | 0.87 |
| adc_bits | sensor | 89.5 (0.96) | 90.9 (0.99) | 93.1 (0.99) | 92.5 (0.98) | 15 % | 2.4 | 2.2 | 0.91 | 0.87 |
| jpeg | digital | 75.3 (0.81) | 88.5 (0.96) | 88.6 (0.94) | 86.9 (0.93) | 29 % | 8.6 | 2.8 | 0.88 | 0.86 |
| nearest_resampling | digital | 28.6 (0.31) | 71.8 (0.78) | 62.3 (0.66) | 59.8 (0.64) | 69 % | 26.6 | 6.1 | 0.80 | 0.85 |
| color_shift | digital | 91.5 (0.99) | 91.5 (0.99) | 94.0 (1.00) | 93.5 (1.00) | 11 % | 2.5 | 2.6 | 0.91 | 0.86 |
| haze | digital | 69.8 (0.75) | 84.3 (0.92) | 85.6 (0.91) | 84.2 (0.90) | 41 % | 6.3 | 3.2 | 0.88 | 0.86 |
| occlusion | scene | 58.0 (0.62) | 72.9 (0.79) | 74.6 (0.79) | 73.3 (0.78) | 53 % | 10.6 | 4.5 | 0.82 | 0.85 |
| background | scene | 92.0 (0.99) | 89.8 (0.98) | 94.0 (1.00) | 93.6 (1.00) | 10 % | 2.4 | 2.3 | 0.91 | 0.87 |
| scale | scene | 81.7 (0.88) | 69.0 (0.75) | 84.7 (0.90) | 84.6 (0.90) | 25 % | 4.2 | 6.4 | 0.90 | 0.83 |

Clean: E sends 10 % of images to the ViT; ECE A 1.7, B 2.3; AUROC A 0.91, B 0.87.

## Accuracy per severity (%)

| degradation | parameter | sev 1 | sev 2 | sev 3 | sev 4 | sev 5 |
|---|---|---|---|---|---|---|
| defocus | PSF radius R (px) | 1: A 93 / B 92 / D 95 | 2: A 92 / B 91 / D 94 | 3: A 90 / B 90 / D 93 | 5: A 76 / B 85 / D 86 | 8: A 46 / B 71 / D 69 |
| gaussian_psf | PSF sigma (px) | 0.5: A 93 / B 92 / D 94 | 1: A 93 / B 91 / D 94 | 2: A 85 / B 88 / D 90 | 3: A 67 / B 82 / D 81 | 5: A 29 / B 56 / D 49 |
| motion_blur | blur length (px) | 3: A 93 / B 92 / D 95 | 7: A 90 / B 90 / D 94 | 11: A 82 / B 86 / D 90 | 17: A 57 / B 79 / D 79 | 25: A 25 / B 65 / D 58 |
| resolution | pixel size factor f | 2: A 93 / B 91 / D 94 | 3: A 89 / B 89 / D 93 | 4: A 83 / B 86 / D 89 | 6: A 52 / B 75 / D 72 | 8: A 24 / B 60 / D 44 |
| chromatic_aberration | lateral CA delta (%) | 0.2: A 93 / B 92 / D 94 | 0.4: A 93 / B 92 / D 94 | 0.6: A 92 / B 91 / D 94 | 0.8: A 92 / B 91 / D 94 | 1.2: A 91 / B 90 / D 94 |
| vignetting | corner illumination | 0.8: A 93 / B 92 / D 94 | 0.6: A 93 / B 92 / D 94 | 0.45: A 93 / B 92 / D 94 | 0.3: A 93 / B 92 / D 94 | 0.2: A 93 / B 92 / D 94 |
| shot_noise | full well N_max (e-) | 2000: A 93 / B 92 / D 94 | 500: A 92 / B 92 / D 94 | 150: A 89 / B 92 / D 93 | 50: A 77 / B 92 / D 91 | 20: A 50 / B 91 / D 87 |
| read_noise | read noise (e-), N_max = 10000 | 20: A 93 / B 92 / D 94 | 50: A 92 / B 92 / D 94 | 100: A 91 / B 92 / D 94 | 200: A 86 / B 91 / D 93 | 400: A 74 / B 90 / D 90 |
| low_light | N_max (e-), read noise 3 e- | 400: A 90 / B 91 / D 93 | 150: A 81 / B 91 / D 92 | 60: A 51 / B 90 / D 86 | 25: A 10 / B 85 / D 75 | 10: A 1 / B 64 / D 57 |
| overexposure | exposure (+EV) | 0.5: A 92 / B 92 / D 94 | 1: A 92 / B 92 / D 94 | 1.5: A 91 / B 91 / D 94 | 2: A 90 / B 90 / D 93 | 3: A 84 / B 84 / D 89 |
| underexposure | exposure (-EV) | 1: A 93 / B 92 / D 94 | 2: A 92 / B 92 / D 94 | 3: A 91 / B 91 / D 94 | 4: A 91 / B 90 / D 94 | 5: A 88 / B 87 / D 92 |
| adc_bits | ADC bits (linear) | 8: A 93 / B 92 / D 94 | 6: A 92 / B 92 / D 94 | 5: A 91 / B 91 / D 94 | 4: A 89 / B 91 / D 93 | 3: A 83 / B 88 / D 90 |
| jpeg | JPEG quality | 50: A 92 / B 92 / D 94 | 30: A 92 / B 91 / D 94 | 15: A 90 / B 91 / D 94 | 8: A 77 / B 88 / D 90 | 4: A 25 / B 80 / D 71 |
| nearest_resampling | factor f | 2: A 91 / B 91 / D 94 | 3: A 35 / B 89 / D 82 | 4: A 16 / B 83 / D 70 | 6: A 1 / B 63 / D 48 | 8: A 1 / B 32 / D 18 |
| color_shift | white balance error (stops) | 0.15: A 92 / B 92 / D 94 | 0.3: A 92 / B 92 / D 94 | 0.5: A 91 / B 91 / D 94 | 0.7: A 91 / B 91 / D 94 | 1.0: A 91 / B 91 / D 93 |
| haze | 1 - transmission | 0.15: A 88 / B 91 / D 93 | 0.3: A 83 / B 89 / D 92 | 0.45: A 76 / B 87 / D 89 | 0.6: A 63 / B 83 / D 84 | 0.75: A 40 / B 71 / D 70 |
| occlusion | occluded share of the car box | 0.1: A 88 / B 89 / D 93 | 0.2: A 81 / B 85 / D 88 | 0.3: A 65 / B 80 / D 83 | 0.45: A 37 / B 65 / D 65 | 0.6: A 19 / B 45 / D 45 |
| background | foreign background weight | 0.2: A 92 / B 92 / D 94 | 0.4: A 92 / B 91 / D 94 | 0.6: A 92 / B 90 / D 94 | 0.8: A 92 / B 89 / D 94 | 1.0: A 91 / B 88 / D 93 |
| scale | scale factor | 0.8: A 93 / B 90 / D 94 | 0.65: A 92 / B 86 / D 94 | 0.5: A 88 / B 76 / D 90 | 0.4: A 80 / B 60 / D 83 | 0.3: A 55 / B 32 / D 62 |
