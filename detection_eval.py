"""Power detector, independent RCS f_l (Swerling-2): Fig. 5 (left) and Fig. 8 ("no processing", "PSK").

The transmit signal illuminating the target is c_l = sqrt(beta)*x_QAM + sqrt(1-beta)*x_CM,
with beta = beta_list[beta_index]: beta_index = 10 -> 16-QAM, beta_index = 0 -> constant modulus (PSK).

The detector statistics are obtained (i) by Monte Carlo simulation and (ii) from the MGF of
Eq. (16) via numerical inverse Laplace transform. The PDFs are cached in results/detect_mgf/.

Usage: python detection_eval.py [beta_index]

Output (figures/<timestamp>/):
    pd_mgf_<beta_index>.txt          PDFs f_D(z|t=0), f_D(z|t=1) from the MGF
    hist_data<beta>.txt              histograms of D for t=1 and t=0
    rate_detect_<beta_index>.txt     simulated and theoretical detection rate over Pf
"""
import os
import sys
from Autoencoder.functions import *
from mpmath import invertlaplace
from scipy.stats import chi2

torch.set_default_device(device)
logging.info("detection_eval.py")

cache_dir = os.path.join("results", "detect_mgf")
os.makedirs(cache_dir, exist_ok=True)


def CFAR_detect(sigIN, N_valid, noise, Pf, cpr):
    """Power detector, Eq. (7). sigIN: (N_valid x K x cpr), noise: noise variance."""
    sig_power = np.sum(np.sum(np.abs(np.reshape(sigIN, (N_valid, cpr, -1)))**2, axis=1), axis=1)
    threshold = noise/2*float(chi2.ppf(1-Pf, cpr*K*2))
    detect = (sig_power > threshold)
    return detect, sig_power, threshold


SNR_s = 10.0**(-5/10)  # sigma_s^2/sigma_ns^2 = -5 dB
sigma_s = np.sqrt(1)
sigma_ns = 1/np.sqrt(SNR_s)
K = 16                 # antennas

M = torch.tensor([16]).to(device)
qam = QAM_encoder(M)
beta = np.linspace(0, 1, 11, endpoint=True)
pf = 10**np.linspace(-8, 0, 72, endpoint=True)  # false alarm rates

plot_l = int(sys.argv[1]) if len(sys.argv) > 1 else 10
print("beta =", beta[plot_l])

N_valid = 100000  # Monte Carlo observations
cpr = [15]        # N_block
# 50 different QAM sequences, each repeated N_valid/50 times
syms = torch.randint(16, (cpr[0], 50)).reshape(50, cpr[0]).repeat(int(N_valid/50), 1)
s_cm = np.exp(1j*np.random.uniform(-np.pi, np.pi, (cpr[0], N_valid)))  # constant-modulus signal
# signal c_l at the target, one row per observation (rows 0..49 are the 50 different sequences)
signal = qam.forward(syms).detach().cpu().numpy()*np.sqrt(beta[plot_l]) + s_cm.T*np.sqrt(1-beta[plot_l])
cl = np.abs(signal)**2  # |c_l|^2


### MGFs, Eq. (16); the PDF is the inverse Laplace transform of M(-s)
def MGF_signal_plus_noise(s):
    # averaged over the 50 transmit sequences
    return ((1/(1+sigma_ns**2*s))**((K-1)*cpr[0]))*np.mean(np.prod(1/(1+(sigma_ns**2+K*sigma_s**2*cl[0:50])*s), axis=1), axis=0)


def MGF_signal_plus_noise0(s):
    return ((1/(1+sigma_ns**2*s))**((K)*cpr[0]))


def detect_pdf_eval():
    t = np.linspace(1, 2500, 2000)
    pdf_0 = [invertlaplace(MGF_signal_plus_noise0, ti, method='dehoog') for ti in t]
    pdf_1 = [invertlaplace(MGF_signal_plus_noise, ti, method='dehoog') for ti in t]
    return t, pdf_0, pdf_1


cache_file = os.path.join(cache_dir, "pdf_detect15"+str(plot_l)+".npy")
try:
    t, pdf_0, pdf_1 = np.load(cache_file, allow_pickle=True)
    print("Load PDF from", cache_file)
except FileNotFoundError:
    print("Calculate PDF (inverse Laplace transform)")
    t, pdf_0, pdf_1 = detect_pdf_eval()
    np.save(cache_file, np.stack((t, pdf_0, pdf_1)))
t = np.asarray(t, dtype=float)
pdf_0 = np.asarray(pdf_0, dtype=float)
pdf_1 = np.asarray(pdf_1, dtype=float)
save_to_txt(np.stack((t, pdf_0, pdf_1)), "pd_mgf_"+str(plot_l), label=["p", "t0", "t1"])

rate_detect = np.zeros(len(pf))
rate_detect_theo = np.zeros(len(pf))

### Monte Carlo simulation
noise = ((np.random.randn(N_valid*cpr[0]*K)+1j*np.random.randn(N_valid*cpr[0]*K))*sigma_ns/np.sqrt(2)).reshape(N_valid, K, cpr[0])
# independent RCS for every snapshot
rcs = ((np.random.randn(N_valid*cpr[0])+1j*np.random.randn(N_valid*cpr[0]))*sigma_s/np.sqrt(2)).repeat(K).reshape(N_valid, cpr[0], K).mT
signaln = signal.repeat(K).reshape(N_valid, cpr[0], K).mT*rcs + noise

for k in range(len(pf)):
    detect, power_stat, th = CFAR_detect(signaln, N_valid, 1/SNR_s, pf[k], cpr[0])
    rate_detect[k] = np.sum(detect)/N_valid
    # theoretical detection probability, Eq. (19)
    ti = np.argmin(np.abs(t-th))
    rate_detect_theo[k] = np.trapezoid(pdf_1[ti:], t[ti:])

### histograms of the detector statistic (Fig. 5)
plt.figure()
t1, x1, _ = plt.hist(power_stat, density=True, bins=50, alpha=0.2, label="t=1")
t2, x2, _ = plt.hist(np.sum(np.sum(np.abs(noise)**2, 1), 1), density=True, bins=50, alpha=0.2, label="t=0")
plt.plot(t, pdf_0, 'x', label="MGF t=0")
plt.plot(t, pdf_1, 'x', label="MGF t=1")
plt.legend()
plt.savefig(os.path.join(figdir, "hist_"+str(plot_l)+".pdf"))
save_to_txt(np.stack((t1, x1[:len(x1)-1], t2, x2[:len(x1)-1])), "hist_data"+str(beta[plot_l]), label=['bin1', 'v1', 'bin2', 'v2'])

save_to_txt(np.stack((pf, rate_detect, rate_detect_theo)), "rate_detect_"+str(plot_l), ["Pf", "Pd", "Pd_theo"])

plt.figure()
plt.semilogx(pf, rate_detect, label="simulation")
plt.semilogx(pf, rate_detect_theo, "--", label="MGF")
plt.xlabel("Pf")
plt.ylabel("Pd")
plt.legend()
plt.grid()
plt.savefig(os.path.join(figdir, "rate_detect_"+str(plot_l)+".pdf"))
