# Phase 5: robustness to image degradation

Question: how do recognition accuracy and the reliability of confidence scores change when image quality degrades in physically meaningful ways? Does the answer depend on the *kind* of degradation, or only on a few quality measures such as MTF50 and SNR?

No model is retrained. Degradation-aware training needs retraining and is left for after Phase 3, once we know where the models fail.

## Run

```bash
python scripts/run_robustness.py        # GPU, ~1-1.5 h: 95 degraded versions of 1,950 test images, YOLO + ViT
python scripts/evaluate_robustness.py   # CPU, ~2 min: results/phase5/
```

## 1. Test images and working resolution

* **Images:** 10 test images per class, 1,950 in total, drawn with seed 0 from the clean test set (no duplicated photos).

  The 95 % confidence half-width of an accuracy near 90 % is about ±1.3 points per condition. Differences smaller than about 2 points between two conditions should not be interpreted.
* **Working resolution:** before any degradation, every image is resized so that its long side is **640 px**, YOLO's input size. All PSF sizes, noise levels and resolutions below are expressed in pixels of this working image.

  Without this step, the same blur in pixels would be negligible on a 5,400 px photo and destructive on a 300 px one. The ViT then resizes the 640 px image to 384 × 384 itself.
* **Clean reference:** the undegraded working image (severity 0) is evaluated through the same pipeline. Every accuracy drop is measured against this reference, not against Phase 1.

## 2. Image formation model

JPEG files store **gamma-encoded sRGB** values V ∈ [0, 1]. Light adds linearly in **linear RGB** L, which is proportional to scene radiance, not in V. The sRGB transfer function (IEC 61966-2-1) is

L = V / 12.92  if V ≤ 0.04045,  else  ((V + 0.055) / 1.055)^2.4

and its inverse is used to re-encode. Optical blur, vignetting, exposure, sensor noise, white balance and haze are applied **in linear RGB**. Digital operations (JPEG, resampling) act on encoded values, so they are applied there.

The simulated camera:

L_sensor(x) = V(x) · [ PSF ⊛ L_scene ](x)          optics: blur, then vignetting V(x)
e(x) ~ Poisson( N_max · 2^EV · L_sensor(x) ) + 𝒩(0, σ_r²)   sensor: photo-electrons + read noise
L_out = clip(e / N_max, 0, 1),  then sRGB encode, 8-bit quantisation, JPEG

* N_max: number of electrons for a white pixel (full well).
* EV: exposure offset in stops.
* σ_r: read noise in electrons.

Each experiment changes **one** factor. All the others stay at their ideal values: no blur, infinite N_max, σ_r = 0.

**Simplified simulation, not a calibrated camera model.** The starting images are already processed photographs: demosaiced, white-balanced, tone-mapped, sharpened and JPEG-compressed, with their own blur and noise. A degradation is therefore applied *on top of* an unknown camera pipeline. The PSF is spatially invariant and the same for the three channels, except in the chromatic-aberration experiment. Noise is generated on RGB pixels, not on a Bayer mosaic. These models are **physically motivated, not physically validated** against a real camera.

## 3. Degradations (5 severities each)

### Optical (linear RGB)

| name | model | severities |
|---|---|---|
| defocus | pillbox PSF, radius R (geometric defocus of an aberration-free lens) | R = 1, 2, 3, 5, 8 px |
| Gaussian PSF | h(r) ∝ exp(−r² / 2σ²) (sum of many small aberrations, or a lens + pixel-aperture approximation) | σ = 0.5, 1, 2, 3, 5 px |
| motion blur | line PSF of length ℓ, random direction per image (uniform camera motion during exposure) | ℓ = 3, 7, 11, 17, 25 px |
| resolution | integrate over f × f pixel blocks (area resampling), then interpolate back to 640 (a sensor with f× larger pixels) | f = 2, 3, 4, 6, 8 |
| chromatic aberration | lateral: R scaled by (1 + δ), B by (1 − δ) about the image centre, G unchanged | δ = 0.2, 0.4, 0.6, 0.8, 1.2 % |
| vignetting | V(r) = (1 + (r/f)²)⁻², i.e. the cos⁴ law of natural vignetting, with f chosen so that the corner receives a fraction c of the centre illumination | c = 0.8, 0.6, 0.45, 0.3, 0.2 |

**PSF, OTF and MTF.** For a spatially invariant system, the image is the convolution L_sensor = h ⊛ L_scene. In the frequency domain, this becomes a product:

L̂_sensor(u, v) = H(u, v) · L̂_scene(u, v),  with  H = 𝓕{h}

H is the **optical transfer function (OTF)**. Its modulus |H| is the **modulation transfer function (MTF)**: the factor by which the contrast of a sinusoidal pattern of frequency (u, v) is reduced. MTF50 is the frequency at which the MTF falls to 0.5, a standard single-number sharpness measure. Here it is in cycles per pixel of the working image, and Nyquist is 0.5.

Analytic MTFs of the PSFs used here (ρ = radial frequency, cycles/px):

* Gaussian: MTF(ρ) = exp(−2π²σ²ρ²), so MTF50 = √(ln 2 / 2π²) / σ ≈ 0.187 / σ.
* Pillbox of radius R: MTF(ρ) = |2 J₁(2πRρ) / (2πRρ)|. It has zeros, so some frequencies are completely lost, and the contrast between the zeros is inverted.
* Line of length ℓ: |sinc(ℓ ρ_∥)| along the motion direction and 1 perpendicular to it. This blur is **anisotropic**.
* Pixel aperture of width f: |sinc(f u) sinc(f v)|. The resampling also adds aliasing above the new Nyquist frequency 1/(2f).

The script computes MTF50 numerically for every PSF: the modulus of the zero-padded discrete Fourier transform of the kernel, averaged over angle (azimuthal average). The analytic Gaussian value is used as a unit test.

This allows the central question of the optical part: **is accuracy a function of MTF50 alone, whatever the PSF shape?** If it is, the points of the four blur types fall on one curve. If not, the shape matters: the zeros of the pillbox, the anisotropy of motion blur.

Limitation: MTF50 is one number. Two PSFs with the same MTF50 can differ at the frequencies that matter for recognising a grille or a badge.

### Sensor (in electrons, linear RGB)

| name | model | severities |
|---|---|---|
| shot noise | Poisson photon noise only, white = N_max e⁻ | N_max = 2000, 500, 150, 50, 20 |
| read noise | Gaussian only, σ_r e⁻ with N_max = 10,000 | σ_r = 20, 50, 100, 200, 400 |
| low light | Poisson + Gaussian, σ_r = 3 e⁻ (typical CMOS) | N_max = 400, 150, 60, 25, 10 |
| overexposure | L · 2^EV, clipped at full well (saturation) | EV = +0.5, +1, +1.5, +2, +3 |
| underexposure | L · 2^−EV, 8-bit sRGB encoding, no gain applied afterwards | EV = 1, 2, 3, 4, 5 |
| ADC bit depth | linear signal quantised to b bits before sRGB encoding | b = 8, 6, 5, 4, 3 |

**Signal-to-noise ratio** at a mid-grey pixel (18 % reflectance, L = 0.18, signal S = 0.18 N_max e⁻):

SNR = S / √(S + σ_r²)

* Shot noise has variance equal to its mean (Poisson). With shot noise alone, SNR = √S: the SNR grows only as the square root of the light.
* With read noise alone, SNR = S / σ_r.
* Results are plotted against 20 log₁₀ SNR, in dB.

The three noise experiments test whether **accuracy depends only on SNR**, or also on the *structure* of the noise. Shot noise is signal-dependent and strongest in the highlights; read noise is uniform and dominates in the shadows.

* **Underexposure** shows what happens when the signal sits in the lowest 8-bit codes without being amplified.
* **The ADC experiment** isolates quantisation. It is the dynamic-range reduction of the brief: with b bits, the darkest step is 2^−b of full scale, and the shadows become posterised.

### Digital (encoded sRGB, except white balance and haze)

| name | model | severities |
|---|---|---|
| JPEG | OpenCV JPEG encoding | quality 50, 30, 15, 8, 4 |
| nearest-neighbour resampling | downsample and upsample by f without low-pass filtering: aliasing and jagged edges | f = 2, 3, 4, 6, 8 |
| colour shift | white-balance error in linear RGB: R × 2^a, B × 2^−a | a = 0.15, 0.3, 0.5, 0.7, 1.0 stops |
| haze / contrast reduction | atmospheric scattering model L = t · L + (1 − t) · A, with airlight A = 0.8 | 1 − t = 0.15, 0.3, 0.45, 0.6, 0.75 |

Resolution reduction (optical) and nearest-neighbour resampling (digital) use the **same sampling factors f**. Comparing them separates the loss of resolution from aliasing artefacts.

### Scene

| name | model | severities |
|---|---|---|
| occlusion | grey rectangle covering a fraction of the true car box, with the box's aspect ratio, at a random position inside the box | 10, 20, 30, 45, 60 % of the box |
| background change | outside the true box (+5 % margin), blend with the background of another test image | weight 0.2, 0.4, 0.6, 0.8, 1.0 |
| scale | shrink the image by s and centre it on a frame filled with the image's mean colour: the car appears farther away (fewer pixels on the car). Mirror padding was rejected because it creates mirrored copies of the car | s = 0.8, 0.65, 0.5, 0.4, 0.3 |

Random choices are drawn from a generator seeded by (condition, image). Every model therefore sees exactly the same degraded images, and every run is identical. These choices are: motion direction, noise, occlusion position, and the background image.

## 4. Systems and metrics

* **Systems.** YOLO (A), ViT (B), log-linear fusion (D) and adaptive inference (E), all with the temperatures, weights and threshold **fitted on clean validation images in Phase 2**. Nothing is re-fitted under degradation, which is how a deployed system would behave.
* The sequential hybrid C is not included: it would need a third pass of the ViT per condition, and in Phase 2 it was not better than A.
* **Metrics per condition:**
  * top-1 accuracy with Wilson interval;
  * accuracy drop relative to clean;
  * ECE and mean confidence: does confidence fall as fast as accuracy?
  * AUROC of the confidence for detecting errors: is the score still useful for rejecting doubtful answers?
  * for E, the share of images sent to the ViT: does adaptive inference automatically spend more computation on degraded images?
* **Summary per degradation:** the mean accuracy over the 5 severities. This plays the role of the corruption accuracy used in robustness benchmarks.

### Limitations known in advance
* Severity levels are not equally spaced in difficulty across degradations. Comparing severity 3 of two degradations is only meaningful through physical quantities (MTF50, SNR, sampling), which is why those plots exist.
* 1,950 images per condition give confidence intervals of about ±1.3 points.
* Calibration is measured with the clean-data temperatures. A system that re-estimates image quality could do better; that is a possible extension.
* A degradation applied to an already processed photo is not the same as a camera that produced it. The conclusions concern the trend, not absolute numbers for a given camera.
