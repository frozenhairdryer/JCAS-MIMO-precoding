# Precoding in MU-MIMO JCAS Systems

Simulation code for the paper

> C. Muth, S. Chimmalgi, and L. Schmalen, "Performance Trade-offs of Precoding in MU-MIMO JCAS Systems:
> From Communications SINR to Detection Rate under Receive Processing"

Parts of this work were presented at ICC 2026:

> C. Muth, S. Chimmalgi, and L. Schmalen, "Precoding design for multi-user MIMO joint communications and sensing,"
> in Proc. IEEE Int. Conf. Commun. (ICC), 2026.

The repository contains

* the analytical SINR expressions of Sec. V (Figs. 3, 4),
* Monte Carlo simulations of the target detectors of Sec. III and IV together with their detection statistics
  obtained from the moment-generating functions (MGFs) of Tab. II by numerical inverse Laplace transform (Figs. 5–9),
* the end-to-end trained MU-MIMO JCAS system (autoencoder) of Sec. VI, its training, and the trained models
  used in the paper (Figs. 10–12).

## Installation

Python >= 3.9 is required.

```
pip install -r requirements.txt
```

A GPU is used automatically if available; it is recommended for training and for the evaluation of Figs. 10–12.

## Repository structure

```
Autoencoder/                   autoencoder (Sec. VI)
    imports.py                 common imports, output folder and logging
    functions.py               QAM mapper, channels, detectors (power detector, sample weighting), metrics, plotting
    NN_classes.py              communication receiver (Decoder), precoder (Beamformer), loss L_comm, saving/loading of models
    training_routine.py        system simulation (system_runner) and training loop (train_network)
    run.py                     training of the three precoder variants
models/                        trained models used for Figs. 10-12 (S_CM.pt, S_QAM_CM.pt, S_QAM.pt)
autoencoder_mimo_beta.py       evaluation of the trained models over |h_target| (Figs. 10-12)
detection_eval.py              power detector, independent RCS (Figs. 5, 8, 9)
detection_eval_receivebf.py    receive beamforming with beam misalignment, independent RCS (Figs. 5, 8, 9)
detection_eval_sw.py           sample weighting, independent RCS (Figs. 5, 8)
detection_eval_staticRCS.py    power detector, receive BF, MF and MF+BF, static RCS (Figs. 6, 7)
sinr_analysis.py               communication SINR (Figs. 3, 4)
requirements.txt               Python packages
```

## Output

All scripts are run from the repository root. Every run creates a folder `figures/<timestamp>/` that contains a log
file, plots (PDF), and the plot data as space-separated text files with a header line (pgfplots format).
Set the environment variable `JCAS_OUTDIR` to write into a given folder instead, e.g.
`JCAS_OUTDIR=out/fig10 python autoencoder_mimo_beta.py`. `sinr_analysis.py` writes directly to `figures/`.

## Reproducing the figures of the paper

| Figure | Command | Plot data |
|---|---|---|
| Fig. 3 | `python sinr_analysis.py` | `sinr_fig3.txt` |
| Fig. 4 | (same run) | `sinr_fig4.txt` |
| Fig. 5, left: D | `python detection_eval.py 10` | `hist_data1.0.txt` (histograms), `pd_mgf_10.txt` (PDFs from the MGF) |
| Fig. 5, middle: D_BF | `python detection_eval_receivebf.py 10 0` | `hist_data10rbf.txt`, `pd_mgf_10rbf0.txt` |
| Fig. 5, right: D_SW | `python detection_eval_sw.py 10` | `hist_data1.0sw.txt`, `pd_mgf10_sw15.txt` |
| Fig. 6 | `python detection_eval_staticRCS.py 10` | `static_hist_<proc>1.0.txt`, `pd_mgf_rcsstatic10.txt`, `pd_mgf_rcsstat_rb10.txt`, `pd_mgf_rcsstat_mf10.txt` |
| Fig. 7 | (same run) | `rate_detect_static_10.txt` (simulated and MGF-based P_d for none, BF, MF, MF+BF) |
| Fig. 8: no processing | `python detection_eval.py 10` | `rate_detect_10.txt` |
| Fig. 8: BF | `python detection_eval_receivebf.py 10 0` | `rate_detect_bf0.txt` |
| Fig. 8: sym. weighting | `python detection_eval_sw.py 10` | `rate_detect_sw10.txt` |
| Fig. 8: PSK | `python detection_eval.py 0` | `rate_detect_0.txt` |
| Fig. 9 | `python detection_eval_receivebf.py 10 <angle>` for `<angle>` in 0, 1, 3, 4, 5, 10;<br>"n.p.": `python detection_eval.py 10` | `rate_detect_bf<angle>.txt`;<br>`rate_detect_10.txt` |
| Fig. 10 | `python autoencoder_mimo_beta.py` | `beampattern_<case>.txt` |
| Fig. 11 | (same run) | `betasweep_BER_<case>.txt` |
| Fig. 12 | (same run) | `betasweep_Pd_<case>.txt` (columns `Pd`, `Pf`: power detector; `Pd_sw`, `Pf_sw`: sample weighting) |

`<case>` is the file name of the model (`S_CM`, `S_QAM_CM`, `S_QAM`); `<proc>` is `none`, `bf`, `mf` or `mfbf`.
The `rate_detect*` files contain the false alarm rate `Pf`, the simulated detection rate `Pd` and the detection
probability `Pd_theo` obtained from the MGF.

Notes:

* The first argument of the detection scripts selects the signal illuminating the target,
  `c = sqrt(beta) x_QAM + sqrt(1-beta) x_CM` with `beta = beta_index/10`: `10` is 16-QAM, `0` is a constant-modulus
  (PSK) signal. The second argument of `detection_eval_receivebf.py` is the beam misalignment in degrees.
* Parameters of Figs. 5–9: K = 16 antennas, N_block = 15, sigma_s^2/sigma_ns^2 = -5 dB.
* The inverse Laplace transforms (`mpmath.invertlaplace`) are slow (up to several hours per script). The resulting
  PDFs are cached in `results/detect_mgf/`; delete this folder after changing a simulation parameter.
* Figs. 10–12 are evaluated with the models in `models/` at SNR_c = 10 dB (sigma_nc^2 = 0.1) and
  sigma_s^2/sigma_ns^2 = -9 dB, N_block = 15 and 100 000 observations per value of |h_target|
  (`--N_valid` to change). Other models are evaluated with `python autoencoder_mimo_beta.py --models <file>.pt ...`.
* Sample weighting in Fig. 12: the sensing receiver knows the transmit streams but not the target angle; it computes
  one sample-weighting statistic per stream that can illuminate a target in the sensing area (S_CM: x_s;
  S_QAM+CM: x_1 and x_s; S_QAM: x_1 and x_2) and detects on the maximum, with a threshold calibrated for
  P_f = 0.01 on simulated noise-only observations.

## Training

The models in `models/` were trained in two steps (pre-training, then fine-tuning from the pre-trained model):

```
python Autoencoder/run.py 0   --phase pretrain --variant S_CM     --seed 1 --out pretrain_x_s_h0.pt
python Autoencoder/run.py 0   --phase finetune --variant S_CM     --seed 1 --init pretrain_x_s_h0.pt --out models/S_CM.pt
python Autoencoder/run.py 0.1 --phase pretrain --variant S_QAM_CM --seed 1 --out pretrain_x_s.pt
python Autoencoder/run.py 0.1 --phase finetune --variant S_QAM_CM --seed 1 --init pretrain_x_s.pt --out models/S_QAM_CM.pt
python Autoencoder/run.py 0.1 --phase pretrain --variant S_QAM    --seed 1 --out pretrain_no_x_s.pt
python Autoencoder/run.py 0.1 --phase finetune --variant S_QAM    --seed 1 --init pretrain_no_x_s.pt --out models/S_QAM.pt
```

| Model | Case in the paper | |h_target| during training |
|---|---|---|
| `models/S_CM.pt` | S_CM: sensing signal x_s and communication signals | 0 |
| `models/S_QAM_CM.pt` | S_QAM+CM: sensing signal x_s and communication signals | 0.1 |
| `models/S_QAM.pt` | S_QAM: communication signals only (no x_s) | 0.1 |

* The first argument of `run.py` is the magnitude of the target interference |h_target| at UE1 during training.
  `--variant S_CM` is always trained with |h_target| = 0 (the argument is ignored); without target interference,
  the training converges to illuminating the sensing area with x_s only (Sec. VI-C).
* `--phase all` (default) runs pre-training and fine-tuning in one call.
* Pre-training (`--pretrain_epochs`, default 200) uses the communication loss and the illumination term of Eq. (47)
  and keeps the model of the last epoch. Fine-tuning adds the detection loss of Eq. (46) in three stages with
  increasing N_block and keeps the model of the best validation epoch of every stage.
* Training parameters: w_s = 0.2, 16-QAM, SNR_c uniformly in [7, 15] dB and sigma_s^2/sigma_ns^2 uniformly in
  [-10, 0] dB, Adam with learning rate 10^-3, 40 000 observations per batch.
* The log file reports the training loss and its terms, the GMI, the validation detection rate and the detection
  rate at sigma_s^2/sigma_ns^2 = -9 dB after every epoch.

## License

This project is licensed under the GNU General Public License v3.0, see `LICENSE`.
