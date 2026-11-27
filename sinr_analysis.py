"""Communication SINR of UE1 with interference by the sensing target (Sec. V): Fig. 3 and Fig. 4.

Parameters of the paper: h_1 = 1, SNR_c = 20 dB (sigma_nc^2 = 0.01), no other user interference.

Fig. 3 (one-tap model):
    SINR_c   = |h1|^2 / (|h_target|^2 + sigma^2)                      Eq. (40), separate sensing signal
    SINR_cs  in [(|h1|-|h_t|)^2, (|h1|+|h_t|)^2] / sigma^2            Eq. (41), x_s = x_1, range over the phase
    mean SINR_cs = (|h1|^2 + |h_t|^2) / sigma^2                       Eq. (42)
Fig. 4 (multi-tap model, x_s = x_1 with equalization):
    MMSE equalizer, closed form Eq. (45) (checked against the integral Eq. (44))
    ZF equalizer: (|h1|^2 - |h_t|^2) / sigma^2

Output: figures/sinr_fig3.txt, figures/sinr_fig4.txt (values in dB)
"""
import os
import numpy as np
import matplotlib.pyplot as plt

h1 = 1.0
sigma2 = 10**(-20/10)                      # sigma_nc^2 for SNR_c = 20 dB
ht = np.linspace(0, 1, 501)                # |h_target|
db = lambda x: 10*np.log10(np.maximum(x, 1e-12))

### Fig. 3
sinr_c = h1**2/(ht**2+sigma2)
sinr_cs_min = (h1-ht)**2/sigma2
sinr_cs_max = (h1+ht)**2/sigma2
sinr_cs_mean = (h1**2+ht**2)/sigma2

### Fig. 4
sinr_mmse = -1 + np.sqrt(((h1-ht)**2+sigma2)*((h1+ht)**2+sigma2))/sigma2   # Eq. (45)
sinr_zf = (h1**2-ht**2)/sigma2

# numerical check of Eq. (45) with Eq. (44) (T = 1, delay n = 1; the result does not depend on the phase of h_target)
w = np.linspace(-np.pi, np.pi, 20001)
H2 = np.abs(h1 + np.outer(ht, np.exp(-1j*w)))**2
J = sigma2/(2*np.pi)*np.trapezoid(1/(H2+sigma2), x=w, axis=1)
print("max deviation of Eq. (45) from the integral Eq. (44): %.2e dB" % np.max(np.abs(db((1-J)/J)-db(sinr_mmse))))

os.makedirs("figures", exist_ok=True)
np.savetxt("figures/sinr_fig3.txt", np.stack((ht, db(sinr_c), db(sinr_cs_min), db(sinr_cs_max), db(sinr_cs_mean))).T,
           header="htarget SINRc SINRcs_min SINRcs_max SINRcs_mean", comments="")
np.savetxt("figures/sinr_fig4.txt", np.stack((ht, db(sinr_mmse), db(sinr_zf), db(sinr_c))).T,
           header="htarget SINR_mmse SINR_zf SINRc", comments="")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].fill_between(ht, db(sinr_cs_min), db(sinr_cs_max), alpha=0.3, label="SINR_cs range")
ax[0].plot(ht, db(sinr_cs_mean), label="mean SINR_cs")
ax[0].plot(ht, db(sinr_c), label="SINR_c")
ax[0].set_ylim(0, 25)
ax[1].plot(ht, db(sinr_mmse), label="x_s = x_1, MMSE")
ax[1].plot(ht, db(sinr_zf), "--", label="x_s = x_1, ZF")
ax[1].plot(ht, db(sinr_c), label="x_s != x_1")
ax[1].set_ylim(10, 30)
for a in ax:
    a.set_xlabel("Interfering tap |h_target|")
    a.set_ylabel("Receive SINR (dB)")
    a.grid()
    a.legend()
plt.tight_layout()
plt.savefig("figures/sinr.pdf")
