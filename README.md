# Classic vs neural channel estimation on a 5G NR uplink (Sionna)

A small CNN that cleans up the least-squares channel estimate, compared against
classic LS and LMMSE estimators and perfect CSI on a standard-compliant 5G NR
PUSCH link over a 3GPP CDL channel, at walking speed and at 300 km/h.

Built with [Sionna](https://github.com/NVlabs/sionna) 2.x (PyTorch). Runs on a
laptop CPU; [`colab.ipynb`](colab.ipynb) trains a bigger network on a free GPU.

This is Phase 2 of my NVIDIA Aerial / 6G learning path, after
[ofdm-from-scratch](https://github.com/Kaushik2210/ofdm-from-scratch) (NumPy
OFDM link) and [nr-resource-grid](https://github.com/Kaushik2210/nr-resource-grid)
(5G NR slot layout).

## The setup

| | |
|---|---|
| Link | 5G NR PUSCH, 12 PRBs (144 subcarriers), 30 kHz SCS, 14-symbol slot, MCS 14 (16-QAM, rate ~0.54), LDPC |
| Pilots | DMRS type 1 on symbols 2 and 11 (`additional_position = 1`) |
| Channel | 3GPP TR 38.901 CDL-C, 300 ns delay spread, 3.5 GHz, SISO |
| Speeds | 3 km/h (Doppler 10 Hz) and 300 km/h (Doppler 972 Hz) |
| SNR | per resource element, `SNR = 1 / no` (channel normalised to unit gain) |

The estimators all have Sionna's interface `est(y, no) -> (h_hat, err_var)`, so
each one plugs into Sionna's full `PUSCHReceiver` (LMMSE equaliser, soft
demapper, LDPC decoder) and is compared on block error rate, not just on MSE.

| Estimator | What it does |
|---|---|
| **LS** | Divide by the DMRS at pilot positions, then linear interpolation in frequency and time. What a basic receiver does. |
| **LMMSE** | Sionna's `LMMSEChannelEstimator` with the channel's true time and frequency covariance, measured separately at each test speed. A "genie" baseline: real receivers have to estimate these statistics. |
| **Neural** | Residual CNN (4 blocks, 32 channels, 75k parameters). Input: the LS grid and the noise level. Output: a correction added to LS. **One network for all speeds**, trained on 0-350 km/h. |
| **Perfect CSI** | The receiver is handed the true channel. Upper bound. |

Two design choices in the network:

* The last layer is initialised to zero, so an untrained network *is* LS
  (there is a test for this) and training can only learn improvements on top.
* The loss is each slot's squared error divided by the LS error on that slot.
  Plain MSE would be dominated by low-SNR slots; this weights every SNR alike
  and directly measures "how much better than LS".

The receiver also needs an error variance with each estimate (it sets how much
the equaliser trusts it). For the neural estimator this comes from a table of
its validation MSE per 2 dB SNR bin, stored inside the model file.

## Results

512 slots per NMSE point, 512 transport blocks per BLER point, same received slots for every estimator.
Full tables: [results/results.md](results/results.md). Zero errors are drawn at 1e-4 on the log plot.

![NMSE](results/nmse.png)
![BLER](results/bler.png)

| NMSE at 10 dB SNR | LS | LMMSE (genie) | Neural |
|---|---|---|---|
| 3 km/h | -16.2 dB | -23.8 dB | -20.4 dB |
| 300 km/h | -13.7 dB | -17.3 dB | -16.5 dB |

| SNR needed for BLER 10% | LS | LMMSE (genie) | Neural | Perfect CSI |
|---|---|---|---|---|
| 3 km/h | ~10.6 dB | ~9.7 dB | ~10.0 dB | ~9.5 dB |
| 300 km/h | ~12.0 dB | ~10.9 dB | ~11.1 dB | ~9.5 dB |

(Thresholds are interpolated from the BLER tables, so treat them as +-0.3 dB.)

**What the numbers say**

* The CNN improves on LS everywhere: 3 to 5 dB lower NMSE at 3 km/h and 1 to 3 dB at
  300 km/h (SNR 0 to 15 dB), and about 1 dB less SNR for 10% BLER at 300 km/h.
* It does **not** beat LMMSE. At 3 km/h LMMSE is still 2.6 to 5.6 dB better in NMSE
  (the gap grows with SNR), though in BLER the two end up within a few tenths of a dB.
* At 300 km/h the neural estimator is within 0.4 to 0.8 dB NMSE of LMMSE
  at 10 dB and above, and the BLER curves almost overlap.
* But the LMMSE here is a genie: it is given covariances measured at the exact
  test speed. The neural network gets no speed information and one set of
  weights covers 0-350 km/h. A real LMMSE receiver would have to estimate those
  statistics and would lose some of its lead.
* Beyond the training range (400 and 500 km/h) the network degrades gracefully
  and keeps its advantage over LS (see the sweep below), rather than collapsing.
* Every estimator is far from perfect CSI at 300 km/h. With two DMRS symbols per
  slot, channel variation between them is the limit, not noise: NMSE flattens
  near -16 to -18 dB however high the SNR goes, and BLER stops improving between 1e-3 and 1e-2.

![Speed sweep](results/nmse_vs_speed.png)

One slot at 300 km/h. LS error is large wherever the interpolation between the two
DMRS symbols misses; LMMSE smooths it; the neural estimator's error looks like LS with
the noise removed.

![One slot](results/grid_example.png)

**Caveats.** A BLER point with 512 blocks near 1% rests on about 5 errors, so
the last points on the 300 km/h curves are noisy (BLER even rises between 14 and 16 dB
for LMMSE and Neural, which is sampling noise, not a trend). One CDL model, one MCS, one training run and one seed.
The network is small (75k parameters, 8k training slots, 20 epochs); a bigger run on a GPU
would probably close more of the LMMSE gap, but I have not tried it.

## Run it

```bash
pip install -r requirements.txt
python train.py           # ~55 min on a 16-thread laptop CPU; --quick for a 1-minute check
python evaluate.py        # figures + results/results.md; --quick for a short run
python -m pytest -q       # 13 tests
```

Trained weights are in `results/neural_estimator.pt` (300 KB), so
`evaluate.py` works without training first.

## Layout

```
nce/system.py       PUSCH config, CDL channel, LS estimator, SNR helpers
nce/estimators.py   LMMSE (covariances from the channel), NeuralEstimator, Sionna wrapper
train.py            dataset generation, training, error-variance calibration
evaluate.py         NMSE and BLER curves, speed sweep, grid example
tests/              link, estimator and receiver-integration checks
colab.ipynb         bigger-network experiment on a Colab GPU (writes *_big results)
GPU_SETUP.md        checklist for getting a GPU box for pyAerial (Phase 3)
```

## What I learned

* **A neural estimator has to beat the right baseline.** Beating LS is easy.
  The honest comparison is LMMSE with true statistics, and a small CNN did not beat that.
  What it does offer is no need to know the speed or delay profile.
* **Initialising the output layer to zero** made training stable from the first
  step and guarantees the network cannot do worse than its starting point, LS.
* **MSE is not the whole story.** At 3 km/h LMMSE has far lower NMSE than
  the CNN, yet block error rates are within a few tenths of a dB, because the
  LDPC decoder and equaliser tolerate some estimation noise.
* **Doppler turns pilots into the bottleneck.** At 300 km/h the error floor comes
  from having only two DMRS symbols, not from noise; adding DMRS symbols
  (`additional_position`) is worth testing next.
* **Sionna 2.x moved to PyTorch**, so older tutorials written for TensorFlow need
  translating. Estimators are plain callables `(y, no) -> (h_hat, err_var)`, which made
  plugging in a custom network easy.
