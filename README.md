# cell-counter

[![CI](https://github.com/SlateGitOrg/cell-counter/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/cell-counter/actions/workflows/ci.yml)

![cell-counter](assets/hero.png)

cell-counter counts nuclei in fluorescence microscopy fields by regressing a density map with a
small U-Net (about 46k parameters, CPU only). The training target is built so that every map sums
exactly to its dot count, which means the quantity the network is trained on is the quantity it
reports. Results are split by density regime (sparse, medium, confluent) and compared with a
threshold-and-label pipeline that is near perfect on separated nuclei and fails on confluent
wells. All data is synthetic and generated from a seed.

## The problem

Cell-biology labs count nuclei in fluorescence fields for proliferation and cytotoxicity assays.
Manual counts take minutes per field and differ between people. The usual automated pipeline is
threshold, then connected components. It undercounts as a culture becomes confluent, because
touching nuclei merge into one blob. That happens in exactly the untreated control wells that
every dose-response curve is normalised against, so the error lands in the denominator of the
whole experiment.

## How it works

```mermaid
flowchart LR
    S["synth<br/>seeded fields + dot annotations"] --> T["targets<br/>count-conserving density maps"]
    S --> C["classical<br/>blur, Otsu, labels, area split"]
    T --> N["model<br/>U-Net density regression<br/>count = sum / scale"]
    N --> TI["tiling<br/>overlap tiles for large fields"]
    TI --> M["metrics<br/>MAE, signed error, GAME(L)<br/>per density regime"]
    N --> M
    C --> M
    T --> M
```

* `synth`: 64x64 training fields and 128x128 tiling fields. Nuclei are rotated elliptical
  Gaussian blobs (radius 2-4 px, taken as two standard deviations) with varying brightness,
  rendered additively. Above 60 nuclei, positions follow a Thomas process (Gaussian offspring around
  parent points). Imaging effects: vignetting, out-of-focus haze, Poisson shot noise and Gaussian
  read noise. Counts run from 5 to 150.
* `targets`: each dot becomes a Gaussian kernel (sigma 1.5 px). The kernel is evaluated only on
  pixels that exist and renormalised, so a dot at a corner still contributes exactly 1.
* `model`: U-Net with two down and two up steps, widths 10/20/40, softplus output. The network is
  trained on density times 100; the reported count is the map sum divided by 100.
* `classical`: Gaussian blur, Otsu threshold (NumPy), `scipy.ndimage.label`, then an area split
  against the median single-nucleus area measured on sparse training fields.
* `tiling`: each 32x32 tile is run with a 32 px halo, only its valid centre is kept, and the
  centres are stitched into one map.
* `metrics`: MAE, signed relative error and GAME(L), stratified by regime: sparse (at most 20
  nuclei), medium (21-60), confluent (more than 60).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # on Linux add: --extra-index-url https://download.pytorch.org/whl/cpu
pytest                             # trains the U-Net once and checks every claim below
python scripts/demo.py             # trains, then prints the per-regime table

cell-counter train --out model.pt  # 400 training fields, 6 epochs
cell-counter count data/sample_field.npy --model model.pt
cell-counter evaluate --model model.pt
cell-counter synth --out field.npy --count 90 --seed 1   # also writes field.dots.npy
```

## Example output

`python scripts/demo.py` (400 train, 100 validation, 150 test fields; 50 test fields per regime):

```text
data: 400 train / 100 val / 150 test fields (64x64, synthetic); baseline single-nucleus area 22 px
trained 6 epochs, best validation epoch 6

regime     fields  cls MAE  cls signed  net MAE  net signed  net GAME2  unif GAME2
----------------------------------------------------------------------------------
sparse         50     0.74       -1.7%     1.21       -1.3%       3.89        9.79
medium         50     6.60      -15.1%     1.65       -0.8%       6.50       18.14
confluent      50    70.60      -62.2%     4.86       -1.0%      13.96       81.40
overall network mean |relative error|: 5.9%; GAME(2) 8.12 vs uniform 36.44
```

`cls` is the classical baseline, `net` the U-Net, `signed` the mean of (predicted - true) / true,
and `unif GAME2` is GAME(2) of a map that spreads the true count uniformly (its GAME(0) is 0).

The committed sample field `data/sample_field.npy` holds 72 nuclei:

```text
$ cell-counter count data/sample_field.npy --model model.pt
count: 73  (raw sum 72.51)
```

## Design decisions

* **Count-conserving targets.** The kernel is renormalised after truncation at the border, so
  the density map of a field with N dots sums to N within 1e-5, edges and corners included. The
  alternative, an unnormalised kernel, silently loses mass at edges and biases counts low.
* **GAME next to MAE.** A network can get the total right by smearing mass across the field.
  GAME(L) sums the absolute error over a 2^L x 2^L grid, so GAME(0) is the count error and GAME(2)
  also charges for mass in the wrong quarter-row and quarter-column. The test requires the network
  to beat a uniform map that has the right total.
* **A strong baseline, and a claim limited to where it fails.** The classical pipeline has MAE
  below 1 on sparse fields, and the network is not better there (1.22 against 0.74 in the run
  above). The advantage is claimed only for medium and confluent fields.
* **Tiling that is exactly equal.** Tiles touching the image border end at that border and the
  tile and halo are multiples of 4, so zero padding and pooling alignment match whole-field
  inference. The test compares the maps pixel by pixel, not only the totals. The cost is extra
  compute: every tile is run with its halo, so interior pixels are processed several times.
* **Additive rendering.** Overlapping nuclei sum their intensity. This is what lets a density
  regressor see the count in a merged blob and what makes thresholding undercount. Real
  nuclei do not add perfectly, so the absolute numbers say nothing about real microscopy.
* **Small and fast.** About 46k parameters and 6 epochs keep the suite near half a minute of CPU
  time. The loss is MSE on the density map plus an L1 term on the field total.

## Testing

```bash
pytest -q
```

86 tests pass. The session fixture trains the network once (seed 0, 6 epochs); the suite takes about
30 s of CPU time on one thread. The tests cover:

* density maps summing to the dot count, including dots within 1 px of an edge or corner;
* GAME(0) equal to the absolute count error and GAME(1) on a hand-computed 4x4 pair;
* the Otsu threshold equal to a brute-force maximiser of between-class variance;
* baseline MAE of at most 0.5 on sparse fields with nuclei at least 8 px apart, and a mean signed
  error of at most -20 % on confluent fields;
* network confluent MAE at most half the baseline's, overall mean relative error at most 10 %,
  confluent mean signed error within 5 %; per regime, the network's MAE at most 4x the baseline's on
  sparse fields (the baseline is near-perfect there, and no win is claimed), at most 0.75x on medium
  and at most 0.5x on confluent;
* network GAME(2) below that of the uniform map;
* tiled counts within 1 % of whole-field counts on 128x128 fields;
* horizontally flipped fields within 3 % on every field (inference averages each map with the
  mirrored pass, so the observed difference is float rounding, below 1e-4 relative), identical
  weights for the same seed, and the CLI output.

The count checks on the trained network carry documented headroom, because float results differ a
little between CPU platforms and so do the trained weights. The flip check does not depend on the
weights (see above). For the others, over training seeds 0-2 before flip symmetrisation was added:
sample-field error 0.5-2.7 nuclei (bound 7), CLI field error 0.2-2.8 (bound 8), network/baseline
MAE ratio 1.65-2.70 sparse, 0.25-0.38 medium, 0.07-0.08 confluent. Not re-measured on other seeds
or on Linux x86 after the change.

"Overall mean relative error" is the mean of |predicted - true| / true over all 150 test fields.

## Project layout

```text
src/cell_counter/
  synth.py        seeded fields, dot annotations, imaging effects
  targets.py      count-conserving density maps
  model.py        U-Net with non-negative output
  classical.py    blur, Otsu, connected components, area split
  tiling.py       whole-field and overlap-tile inference
  metrics.py      MAE, signed error, GAME(L), stratification
  regimes.py      sparse / medium / confluent definitions
  training.py     seeded training loop, checkpoints
  evaluation.py   splits, baseline calibration, regime table
  cli.py          synth, train, count, evaluate
scripts/demo.py   trains and prints the regime table
data/             one committed 64x64 sample field and its dots
tests/            pytest suite
```

## License

MIT. See [LICENSE](LICENSE).
