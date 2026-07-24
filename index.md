---
title: Vertical Waves in Gaia DR2
subtitle: A computational reproduction of Bennett & Bovy (2019)
exports:
  - format: pdf
---

## Abstract

The Milky Way's stellar disc is not perfectly settled. Vertical disturbances
appear both in how stars are distributed above and below the Galactic plane and
in how they move through it. We reproduce the solar-neighbourhood analysis of
[Bennett & Bovy (2019)](https://doi.org/10.1093/mnras/sty2813) using Gaia DR2,
APOGEE DR14, and GALAH DR2.1. The calculation fits the Sun's height from
main-sequence number counts, measures the North/South asymmetry as a function of
height, and independently traces the mean vertical velocity with three
radial-velocity samples.

Before correcting for the asymmetric stellar distribution, the reproduction
finds $z_\odot =$ {astra:value pm=true sig=4}`outputs.zsun_preliminary` pc. After
folding the measured asymmetry back into the density model, the estimate becomes
$z_\odot =$ {astra:value pm=true sig=4}`outputs.zsun_iterated` pc, compared with
$20.8 \pm 0.3$ pc in the published analysis. The number counts recover the
wave-like deficit near $|z| \simeq 0.4$ kpc and excesses near $0.7$ and
$1.1$ kpc, while the velocity profiles reproduce the symmetric dip around
$|z| \simeq 0.5$ kpc.

> **Attribution.** The scientific method and target measurements reproduced
> here originate with Morgan Bennett and Jo Bovy. This is an independent
> computational reproduction, not a manuscript authored or endorsed by the
> original paper's authors.

## 1. A disc out of equilibrium

In an equilibrium picture, the vertical density of disc stars should be
approximately symmetric about a single mid-plane and their mean vertical motion
should vary smoothly with height. Gaia's precision astrometry makes departures
from that picture directly measurable. {astra:cite:t}`prior_insights.zsun_final_asymmetry_corrected`
used the local number-count imbalance and vertical velocities to show that the
solar neighbourhood carries coherent structure on several hundred-parsec
scales.

This reproduction follows the paper's two complementary diagnostics. The first
uses photometric and astrometric selections to construct $n(z)$ and the
North/South asymmetry $A(|z|)$. The second combines astrometry with line-of-sight
velocities to estimate $\langle V_z\rangle(z)$. Their shared baseline is the
active {astra}`universes.baseline` universe, which records every selected
methodological option rather than leaving those choices implicit.

:::{astra} universes.baseline
:::

## 2. Data and stellar selections

Four public catalog products feed the analysis: a Gaia DR2 number-count query,
a separate Gaia DR2 radial-velocity sample, APOGEE DR14, and GALAH DR2.1. The
spectroscopic samples provide radial velocities; Gaia supplies the parallaxes,
proper motions, and photometry needed to place all three velocity samples in a
common Galactic frame.

:::{astra} inputs
:::

Distances follow the paper's direct
{astra}`inverse-parallax choice <decisions.distance_estimator>`, restricted to stars with
{astra}`parallax_over_error greater than five <decisions.parallax_quality_cut>`.
The number-count sample lies in a 250 pc cylinder around the Sun and uses
$7 < G < 17$, choices documented by
{astra:cite}`prior_insights.cylinder_radius_250pc` and
{astra:cite}`prior_insights.magnitude_range_7_to_17`. For additional astrometric
quality filtering, the baseline selects
{astra:value}`decisions.astrometric_quality_cut`, matching the paper's
completeness-first selection.

Main-sequence stars are divided into 0.1-mag $G_{BP}-G_{RP}$ colour bins. Within
each colour slice, a Gaussian fit locates the main-sequence peak and defines a
$\pm2\sigma$ absolute-magnitude window. {astra:ref}`outputs.colour_magnitude_selection`
shows the full selection geometry, while {astra:ref}`outputs.cmd_gaussfit`
shows representative Gaussian fits.

:::{astra} outputs.colour_magnitude_selection
:caption: Gaia DR2 colour-absolute-magnitude distribution and the per-colour main-sequence selections used for the number-count analysis.
:::

:::{astra} outputs.cmd_gaussfit
:caption: Gaussian fits to representative colour slices; each fitted peak defines the corresponding two-sigma absolute-magnitude window.
:::

The omission of the stricter Lindegren et al. astrometric cuts is testable rather
than assumed. {astra:ref}`outputs.completeness_check` compares the baseline
counts with a tighter parallax cut and with the Lindegren-style selection. The
sample size changes, but the qualitative vertical structure remains.

:::{astra} outputs.completeness_check
:caption: Completeness stress test under a tighter parallax-quality threshold and Lindegren-style astrometric cuts.
:::

## 3. Vertical density and the Sun's height

For each colour bin, stars are counted in 25 pc slices of heliocentric height.
The baseline {astra}`vertical density model <decisions.vertical_density_model>`
is the paper's two-component profile

```{math}
:label: double-sech-model
n(z) = N_0\left[
\operatorname{sech}^2\!\left(\frac{z+z_\odot}{2H_1}\right)
+ f\,\operatorname{sech}^2\!\left(\frac{z+z_\odot}{2H_2}\right)
\right].
```

The likelihood is Poisson in the binned counts. Each colour bin is optimized and
then sampled with MCMC; the per-bin $z_\odot$ estimates are combined by the
bootstrap procedure selected through {astra}`decisions.zsun_fit_method`.
{astra:ref}`outputs.number_count_profiles` shows the fitted profiles and their
fractional residuals.

:::{astra} outputs.number_count_profiles
:caption: Vertical number-count profiles in each colour bin with the fitted two-component sech-squared model and fractional residuals.
:::

The first pass assumes that the underlying counts are symmetric about the fitted
plane. It returns

:::{astra} outputs.zsun_preliminary
:::

or $z_\odot =$ {astra:value pm=true sig=4}`outputs.zsun_preliminary` pc. That
agrees with the published preliminary value of $20.3 \pm 0.7$ pc.

The paper then measures $A(|z|)$, smooths it, and refits the counts with the
asymmetry included. The selected
{astra}`asymmetry-correction iteration <decisions.asymmetry_correction_iteration>`
moves the combined estimate to

:::{astra} outputs.zsun_iterated
:::

or $z_\odot =$ {astra:value pm=true sig=4}`outputs.zsun_iterated` pc. The shift
brings the colour bins into closer mutual agreement, as seen in
{astra:ref}`outputs.zsun_per_bin`.

:::{astra} outputs.zsun_per_bin
:caption: Solar-height estimates by colour bin before and after correcting the density model with the measured North/South asymmetry.
:::

:::{astra} findings.zsun_preliminary_replicates_paper
:compact:
:::

:::{astra} findings.zsun_iterated_replicates_paper
:compact:
:::

## 4. The North/South number-count wave

At each absolute height, the analysis compares the positive- and negative-$z$
counts through

```{math}
:label: asymmetry-definition
A(|z|) = \frac{n(+|z|)-n(-|z|)}{n(+|z|)+n(-|z|)}.
```

A flat, equilibrium distribution would remain near zero after correcting for
the Sun's offset. Instead, {astra:ref}`outputs.number_count_asymmetry` shows a
coherent oscillation: a strong negative excursion around $0.4$--$0.5$ kpc,
a positive feature around $0.7$ kpc, and another positive feature near
$1.1$ kpc. These locations reproduce the principal structure identified in the
published Figure 6.

:::{astra} outputs.number_count_asymmetry
:caption: Replicated North/South number-count asymmetry. The coloured measurements combine the independent colour bins; the smooth curve traces the coherent vertical wave.
:::

:::{astra} findings.number_count_wave_features_replicate_paper
:compact:
:::

## 5. The vertical-velocity wave

The kinematic arm uses Gaia RVS, APOGEE DR14, and GALAH DR2.1. Each survey has a
different useful volume, so the baseline applies the paper's
{astra}`per-survey cylindrical radii <decisions.vz_per_survey_radius>`: 250 pc
for Gaia RVS, 500 pc for APOGEE, and 2 kpc for GALAH. Proper motions, radial
velocities, sky positions, and inverse-parallax distances are transformed into
Galactic Cartesian velocities. The selected solar vertical peculiar velocity,
{astra:value}`decisions.w_sun_value`, is then added to place the profiles in the
Galactic rest frame.

The three samples occupy visibly different regions of colour-magnitude space:

:::{astra} outputs.cmd_velocity_samples
:caption: Colour-magnitude distributions of the Gaia RVS, GALAH DR2.1, and APOGEE DR14 velocity samples after their survey-specific spatial selections.
:::

Running medians use 25 pc bins inside $|z|<0.5$ kpc and 100 pc bins farther
from the plane, following {astra:cite}`prior_insights.vz_smoothing_running_median_bins`.
Despite their different selection functions, all three profiles show the same
broad symmetric depression near $|z|\simeq0.5$ kpc.

:::{astra} outputs.vertical_velocity_profile
:caption: Mean vertical velocity as a function of height for the three radial-velocity samples, shifted by the fitted solar height.
:::

:::{astra} findings.vz_dip_at_0p5_kpc
:compact:
:::

## 6. Joint view of the disturbance

The two observables are not separate curiosities. Plotted together in
{astra:ref}`outputs.summary_plot`, the density asymmetry and mean vertical
velocity vary on comparable height scales. The number counts trace where stars
are over- or under-represented relative to the opposite side of the plane; the
velocity profiles show that the same region is dynamically moving. Their
coexistence is the central evidence for a vertically perturbed local disc.

:::{astra} outputs.summary_plot
:caption: Joint summary of the mirrored number-count asymmetry and the three mean vertical-velocity profiles.
:::

## 7. Decisions and provenance

The displayed results correspond to one fully declared baseline universe. The
three panels below expose the most consequential methodological choices and
their alternatives; hover references throughout the article connect every
claim to the same structured records.

:::{astra} decisions.vertical_density_model
:::

:::{astra} decisions.asymmetry_correction_iteration
:::

:::{astra} decisions.vz_running_median_bins
:::

The complete output register is included below. Produced figures and metrics
resolve from committed artifacts under `results/baseline/<output-id>/`; the
generated conclusion output remains pending because this MyST article now owns
the publication narrative.

:::{astra} outputs
:::

## 8. Scope and limitations

This repository commits the analysis specification, implementation, reference
tables, baseline universe, and lightweight result products required to inspect
the reproduction. The multi-gigabyte Gaia, APOGEE, and GALAH source catalogues
are intentionally not redistributed; the loaders retrieve them from their
public archives. Consequently, the article is immediately inspectable, while a
full rerun still requires network access and substantial local storage.

The agreement reported here should be read as a reproduction check, not as an
independent reanalysis with different modelling assumptions. The baseline is
deliberately paper-faithful, including inverse-parallax distances, the omitted
Lindegren cuts, the two-component density profile, and the paper's binning and
bootstrap conventions. Alternative options are recorded in `astra.yaml`, but
the committed figures represent only the `baseline` universe.

## 9. Conclusions

The reproduction recovers all three headline signatures of the original
analysis: a solar height near 21 pc after asymmetry correction, a wave-like
North/South number-count imbalance, and a symmetric vertical-velocity dip near
$|z|\simeq0.5$ kpc across three radial-velocity surveys. More importantly, the
result is inspectable as a chain: prose references structured decisions and
findings, figures resolve from registered outputs, and measured solar-height
values are interpolated directly from the committed JSON products rather than
retyped into the article.

The original study is [Bennett & Bovy (2019), *Vertical waves in the solar
neighbourhood in Gaia DR2*](https://doi.org/10.1093/mnras/sty2813), also
available as [arXiv:1809.03507](https://arxiv.org/abs/1809.03507).
