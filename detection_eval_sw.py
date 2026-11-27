"""Sample weighting, independent RCS f_l: Fig. 5 (right) and Fig. 8 ("sym. weighting").

Detector of Eq. (31) with weights w_l = sigma_s^2|c_l|^2 / (sigma_ns^2 + K sigma_s^2|c_l|^2),
normalized to mean 1 over the observation. Since the noise-only statistic depends on the
transmit sequence, the threshold is obtained from the noise PDF computed from the MGF.

Usage: python detection_eval_sw.py [beta_index]   (10 -> 16-QAM (default), 0 -> constant modulus)

Output (figures/<timestamp>/):
    pd_mgf<beta_index>_sw15.txt     PDFs from the MGF (Tab. II, sample weighting)
    hist_data<beta>sw.txt           histograms of D_SW for t=1 and t=0
    rate_detect_sw<beta_index>.txt  Pf (target), Pf (achieved in simulation), simulated and theoretical Pd
"""
import os
import sys
from Autoencoder.functions import *
from mpmath import invertlaplace
from scipy.stats import chi2

torch.set_default_device(device)
logging.info("detection_eval_sw.py")

cache_dir = os.path.join("results", "detect_mgf")
os.makedirs(cache_dir, exist_ok=True)

K = 16  # antennas


def CFAR_detect(sigIN, N_valid, noise, Pf, cpr, xs, K=16, thresh=None):
    """Sample weighting detector, Eq. (31).

    sigIN: (N_valid x K x cpr) receive signal, noise: noise variance sigma_ns^2,
    xs: (N_valid x 1 x cpr) signal c_l at the target, thresh: detection threshold
    (if None: chi-squared threshold of the unweighted power detector).
    """
    xs_corr = 1*np.abs(xs)**2/(noise+K*np.abs(xs)**2)
    sig_power = np.sum(np.sum(np.abs(sigIN)**2*xs_corr, axis=1), axis=1)/np.mean(xs_corr, axis=2).reshape(-1)
    if thresh is None:
        threshold = noise/2*float(chi2.ppf(1-Pf, cpr*K*2))
    else:
        threshold = thresh
    detect = (sig_power > threshold)
    return detect, sig_power, threshold


SNR_s = 10.0**(-5/10)  # sigma_s^2/sigma_ns^2 = -5 dB
sigma_s = np.sqrt(1)
sigma_ns = 1/np.sqrt(SNR_s)

M = torch.tensor([16]).to(device)
qam = QAM_encoder(M)
beta = np.linspace(0, 1, 11, endpoint=True)
pf = 10**np.linspace(-8, 0, 72, endpoint=True)
pf2 = np.zeros_like(pf)  # false alarm rate achieved in the simulation

plot_l = int(sys.argv[1]) if len(sys.argv) > 1 else 10
print("beta =", beta[plot_l])

N_valid = 300000
cpr = [15]  # N_block
# 50 different QAM sequences, each repeated N_valid/50 times
syms = torch.randint(16, (cpr[0], 50)).reshape(50, cpr[0]).repeat(int(N_valid/50), 1)
xs = qam.forward(syms).detach().cpu().numpy()
# signal c_l at the target (one row per observation)
xs = (np.outer(xs, np.sqrt(beta[plot_l])) + np.outer(np.exp(1j*np.random.uniform(-np.pi, np.pi, (cpr[0], N_valid))), np.sqrt(1-beta[plot_l]))).reshape(N_valid, cpr[0])


### MGFs (Tab. II, independent RCS, sample weighting), averaged over the 50 sequences
def MGF_signal_plus_noise(s):
    factor = np.abs(xs[:50])**2/(sigma_ns**2+K*np.abs(xs[:50])**2*sigma_s**2)
    factor = factor/np.mean(factor, axis=1).reshape(-1, 1)  # normalized weights w_samp
    return np.mean(np.prod(((1/(1+factor*sigma_ns**2*s))**((K-1))*1/(1+(factor*sigma_ns**2+K*sigma_s**2*np.abs(xs[:50])**2*factor)*s)), axis=1), axis=0)


def MGF_signal_plus_noise0(s):
    factor = np.abs(xs[:50])**2/(sigma_ns**2+K*np.abs(xs[:50])**2*sigma_s**2)
    factor = factor/np.mean(factor, axis=1).reshape(-1, 1)
    return np.mean(np.prod((1/(1+factor*sigma_ns**2*s))**((K)), axis=1))


def detect_pdf_eval():
    t = np.linspace(1, 1800, 1500)
    pdf_0 = [invertlaplace(MGF_signal_plus_noise0, ti, method='dehoog') for ti in t]
    pdf_1 = [invertlaplace(MGF_signal_plus_noise, ti, method='dehoog') for ti in t]
    return t, pdf_0, pdf_1


cache_file = os.path.join(cache_dir, "pdf_detect"+str(plot_l)+"_sw15.npy")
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
save_to_txt(np.stack((t, pdf_0, pdf_1)), "pd_mgf"+str(plot_l)+"_sw15", label=["p", "t0", "t1"])

rate_detect = np.zeros(len(pf))
rate_detect_theo = np.zeros(len(pf))

### Monte Carlo simulation
signal = xs.reshape(N_valid, cpr[0])
noise = ((np.random.randn(N_valid*cpr[0]*K)+1j*np.random.randn(N_valid*cpr[0]*K))*sigma_ns/np.sqrt(2)).reshape(N_valid, K, cpr[0])
rcs = ((np.random.randn(N_valid*cpr[0])+1j*np.random.randn(N_valid*cpr[0]))*sigma_s/np.sqrt(2)).repeat(K).reshape(N_valid, cpr[0], K).mT
signaln = (signal.repeat(K).reshape(N_valid, cpr[0], K).transpose(0, 2, 1)*rcs + noise)

p0 = np.cumsum(pdf_0)*(t[1]-t[0])  # CDF of the noise-only statistic
for k in range(len(pf)):
    # threshold for false alarm rate pf[k] from the noise PDF
    thresh = t[np.argmin(np.abs((1-pf[k])-p0))]
    detect, power_stat, th = CFAR_detect(signaln, N_valid, 1/SNR_s, pf[k], cpr[0], xs.reshape(-1, 1, cpr[0]), K, thresh)
    rate_detect[k] = np.sum(detect)/N_valid

    detectn, power_statn, thn = CFAR_detect(noise, N_valid, 1/SNR_s, pf[k], cpr[0], xs.reshape(-1, 1, cpr[0]), K, thresh)
    pf2[k] = np.mean(detectn)
    ti = np.argmin(np.abs(t-th))
    rate_detect_theo[k] = np.trapezoid(pdf_1[ti:], t[ti:])

### histograms of the detector statistic (Fig. 5)
plt.figure()
t1, x1, _ = plt.hist(power_stat, density=True, bins=50, alpha=0.2, label="t=1")
xs_corr = 1*np.abs(xs.reshape(N_valid, 1, -1))**2/(sigma_ns**2+K*np.abs(xs.reshape(N_valid, 1, -1))**2)
xs_corr = xs_corr/np.mean(xs_corr, axis=2).reshape(-1, 1, 1)
t2, x2, _ = plt.hist(np.sum(np.sum(np.abs(noise**2)*xs_corr, 2), 1), density=True, bins=50, alpha=0.2, label="t=0")
plt.plot(t, pdf_0, 'x', label="MGF t=0")
plt.plot(t, pdf_1, 'x', label="MGF t=1")
plt.legend()
plt.savefig(os.path.join(figdir, "hist_sw"+str(plot_l)+".pdf"))
save_to_txt(np.stack((t1, x1[:len(x1)-1], t2, x2[:len(x1)-1])), "hist_data"+str(beta[plot_l])+"sw", label=['bin1', 'v1', 'bin2', 'v2'])

save_to_txt(np.stack((pf, pf2, rate_detect, rate_detect_theo)), "rate_detect_sw"+str(plot_l), ["Pf", "pf2", "Pd", "Pd_theo"])

plt.figure()
plt.semilogx(pf, rate_detect, label="simulation")
plt.semilogx(pf, rate_detect_theo, "--", label="MGF")
plt.xlabel("Pf")
plt.ylabel("Pd")
plt.legend()
plt.grid()
plt.savefig(os.path.join(figdir, "rate_detect_sw"+str(plot_l)+".pdf"))
