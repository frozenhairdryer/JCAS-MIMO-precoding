"""Static RCS f (Swerling-1) with different receive processing: Fig. 6 and Fig. 7.

Detectors: power detector (Eq. (7)), receive BF (Eq. (32)), matched filter (Eq. (30)) and
MF + receive BF. The MGFs are given in Tab. II (static RCS); the target is at theta = 0 and
receive BF is perfectly aligned.

Usage: python detection_eval_staticRCS.py [beta_index]   (10 -> 16-QAM (default), 0 -> constant modulus)

Output (figures/<timestamp>/):
    pd_mgf_rcsstat_<proc><beta_index>.txt    PDFs from the MGF, proc in {none, rb, mf, mfbf}
    static_hist_<proc><beta>.txt             histograms of the detector statistics for t=1 and t=0
    rate_detect_static_<beta_index>.txt      simulated and theoretical detection rates over Pf
"""
import os
import sys
from Autoencoder.functions import *
from mpmath import invertlaplace
from scipy.stats import chi2

torch.set_default_device(device)
logging.info("detection_eval_staticRCS.py")

cache_dir = os.path.join("results", "detect_mgf")
os.makedirs(cache_dir, exist_ok=True)


def CFAR_detect(sigIN, N_valid, noise, Pf, cpr, thresh=None):
    """Power detector, Eq. (7). sigIN: (N_valid x k x cpr), noise: noise variance per sample."""
    sig_power = np.sum(np.sum(np.abs(np.reshape(sigIN, (N_valid, -1, cpr)))**2, axis=1), axis=1)
    k = sigIN.shape[1]
    threshold = noise/2*float(chi2.ppf(1-Pf, cpr*k*2)) if thresh is None else thresh
    detect = (sig_power > threshold)
    return detect, sig_power, threshold


def CFAR_detectmf(sigIN, N_valid, noise, Pf, cpr, sig, thresh=None):
    """Detector after matched filtering, Eq. (30); normalized by the energy of the sequence sig."""
    sig_power = np.sum(np.sum(np.abs(np.reshape(sigIN, (N_valid, cpr, -1)))**2, axis=1), axis=1)/np.sum(np.abs(sig)**2, axis=1)
    k = sigIN.shape[1]
    threshold = noise/2*float(chi2.ppf(1-Pf, 2*k)) if thresh is None else thresh
    detect = (sig_power > threshold)
    return detect, sig_power, threshold


SNR_s = 10.0**(-5/10)  # sigma_s^2/sigma_ns^2 = -5 dB
sigma_s = np.sqrt(1)
sigma_ns = 1/np.sqrt(SNR_s)
K = 16

M = torch.tensor([16]).to(device)
qam = QAM_encoder(M)
beta = np.linspace(0, 1, 11, endpoint=True)
pf = 10**np.linspace(-5, 0, 72, endpoint=True)

plot_l = int(sys.argv[1]) if len(sys.argv) > 1 else 10
print("beta =", beta[plot_l])

torch.manual_seed(5)
N_valid = 100000
cpr = [15]  # N_block
D = 50      # number of different transmit sequences
syms = torch.randint(16, (cpr[0], D)).reshape(D, cpr[0])
syms = syms.repeat(int(N_valid/D), 1)
xs = qam.forward(syms).detach().cpu().numpy()  # known sensing sequence x_s (used by the MF)
# signal c_l at the target
cl = (np.outer(qam.forward(syms).detach().cpu().numpy(), np.sqrt(beta[plot_l])) + np.outer(np.exp(1j*np.random.uniform(-np.pi, np.pi, (cpr[0], N_valid))), np.sqrt(1-beta[plot_l]))).reshape(N_valid, cpr[0])

# perfectly aligned receive beamformer (target at theta = 0)
phi_bf = 0
receive_bf = np.exp(1j*np.pi*np.sin(phi_bf)*np.arange(K)).reshape(1, -1, 1)
b = np.abs(np.sum(receive_bf))


def mgf_pdf(mgf0, mgf1, t, name):
    """Inverse Laplace transform of the MGFs for t=0 and t=1 on the grid t (cached)."""
    cache_file = os.path.join(cache_dir, name+".npy")
    try:
        t, pdf_0, pdf_1 = np.load(cache_file, allow_pickle=True)
        print("Load PDF from", cache_file)
    except FileNotFoundError:
        print("Calculate PDF", name)
        pdf_0 = [invertlaplace(mgf0, ti, method='dehoog') for ti in t]
        pdf_1 = [invertlaplace(mgf1, ti, method='dehoog') for ti in t]
        np.save(cache_file, np.stack((t, pdf_0, pdf_1)))
    t, pdf_0, pdf_1 = (np.asarray(v, dtype=float) for v in (t, pdf_0, pdf_1))
    save_to_txt(np.stack((t, pdf_0, pdf_1)), "pd_mgf_"+name.replace("pdf_detect_", ""), label=["p", "t0", "t1"])
    return t, pdf_0, pdf_1


### MGFs of Tab. II (static RCS), averaged over the D = 50 transmit sequences
# no receive processing, Eq. (18)
def MGF_signal_plus_noise(s):
    return (1/(1+sigma_ns**2*s))**((K*cpr[0]-1))*np.mean(1/(1+(sigma_ns**2+K*sigma_s**2*np.sum(np.abs(cl[0:50])**2, axis=1))*s), axis=0)


def MGF_signal_plus_noise0(s):
    return ((1/(1+sigma_ns**2*s))**((K)*cpr[0]))


# receive beamforming
def MGF_signal_plus_noise1(s):
    return (1/(1+K*sigma_ns**2*s))**((cpr[0]-1))*np.mean(1/(1+(K*sigma_ns**2+b**2*sigma_s**2*np.sum(np.abs(cl[0:50])**2, axis=1))*s), axis=0)


def MGF_signal_plus_noise01(s):
    return ((1/(1+np.sum(np.abs(receive_bf)**2)*sigma_ns**2*s))**(cpr[0]))


# matched filter
def MGF_signal_plus_noise2(s):
    return np.mean((1/(1+sigma_ns**2*s))**((K-1))*1/(1+(sigma_ns**2+K*sigma_s**2*np.abs(np.sum(cl[0:50]*np.conj(xs[:50]), axis=1))**2/np.sum(np.abs(xs[:50])**2, axis=1))*s))


def MGF_signal_plus_noise02(s):
    return np.mean((1/(1+sigma_ns**2*s))**(K))


# matched filter + receive beamforming
def MGF_signal_plus_noise3(s):
    return np.mean(1/(1+(K*sigma_ns**2+b**2*sigma_s**2*np.abs(np.sum(cl[0:50]*np.conj(xs[:50]), axis=1))**2/np.sum(np.abs(xs[:50])**2, axis=1))*s))


def MGF_signal_plus_noise03(s):
    return np.mean((1/(1+K*sigma_ns**2*s)))


t, pdf_0, pdf_1 = mgf_pdf(MGF_signal_plus_noise0, MGF_signal_plus_noise, np.linspace(1, 10000, 7500), "pdf_detect_rcsstatic"+str(plot_l))
trb, pdf_0_rb, pdf_1_rb = mgf_pdf(MGF_signal_plus_noise01, MGF_signal_plus_noise1, np.linspace(1, 60000, 15000), "pdf_detect_rcsstat_rb"+str(plot_l))
tmf, pdf_0_mf, pdf_1_mf = mgf_pdf(MGF_signal_plus_noise02, MGF_signal_plus_noise2, np.linspace(1, 80000/15, 3000), "pdf_detect_rcsstat_mf"+str(plot_l))
tmfbf, pdf_0_mfbf, pdf_1_mfbf = mgf_pdf(MGF_signal_plus_noise03, MGF_signal_plus_noise3, np.linspace(1, 500000/15, 10000), "pdf_detect_rcsstat_mfbf"+str(plot_l))


def theo_rate(th, t, pdf_1):
    """Detection probability, Eq. (19): integral of the PDF above the threshold."""
    ti = np.argmin(np.abs(t-th))
    return np.trapezoid(pdf_1[ti:], t[ti:])


rate_detect = np.zeros((4, len(pf)))       # none, BF, MF, MF+BF
rate_detect_theo = np.zeros((4, len(pf)))

### Monte Carlo simulation
signal = cl
noise = ((np.random.randn(N_valid*cpr[0]*K)+1j*np.random.randn(N_valid*cpr[0]*K))*sigma_ns/np.sqrt(2)).reshape(N_valid, K, cpr[0])
# one RCS realization per observation (static over the N_block snapshots)
rcs = ((np.random.randn(N_valid)+1j*np.random.randn(N_valid))*sigma_s/np.sqrt(2)).repeat(K).repeat(cpr[0]).reshape(N_valid, cpr[0], K).mT
signaln = signal.repeat(K).reshape(N_valid, cpr[0], K).mT*rcs + noise

xs_ex = np.conj(xs.repeat(K).reshape(N_valid, cpr[0], K).mT)       # matched filter x_s^*
bf = np.sum(signaln*receive_bf, axis=1).reshape(N_valid, 1, cpr[0])   # receive BF
mf = np.sum(signaln*xs_ex, axis=2).reshape(N_valid, K, 1)            # matched filter
mfbf = np.sum(np.sum(signaln*receive_bf*xs_ex, axis=1), axis=1).reshape(N_valid, 1, 1)

for k in range(len(pf)):
    detect, power_stat, th = CFAR_detect(signaln, N_valid, 1/SNR_s, pf[k], cpr[0])
    rate_detect[0, k] = np.sum(detect)/N_valid
    rate_detect_theo[0, k] = theo_rate(th, t, pdf_1)

    detectbf, power_statbf, thbf = CFAR_detect(bf, N_valid, K/SNR_s, pf[k], cpr[0])
    rate_detect[1, k] = np.sum(detectbf)/N_valid
    rate_detect_theo[1, k] = theo_rate(thbf, trb, pdf_1_rb)

    detectmf, power_statmf, thmf = CFAR_detectmf(mf, N_valid, 1/SNR_s, pf[k], 1, xs)
    rate_detect[2, k] = np.sum(detectmf)/N_valid
    rate_detect_theo[2, k] = theo_rate(thmf, tmf, pdf_1_mf)

    detectmfbf, power_statmfbf, thmfbf = CFAR_detectmf(mfbf, N_valid, K/SNR_s, pf[k], 1, xs)
    rate_detect[3, k] = np.sum(detectmfbf)/N_valid
    rate_detect_theo[3, k] = theo_rate(thmfbf, tmfbf, pdf_1_mfbf)

### histograms of the detector statistics (Fig. 6), noise-only statistics for t=0
noise_stats = {
    "none": np.sum(np.sum(np.abs(noise)**2, 1), 1),
    "bf": np.sum(np.abs(np.sum(noise*receive_bf, 1))**2, 1),
    "mf": np.sum(np.abs(np.sum(noise*xs_ex, 2))**2, 1)/np.sum(np.abs(xs)**2, axis=1),
    "mfbf": np.abs(np.sum(np.sum(receive_bf*noise*xs_ex, 2), 1))**2/np.sum(np.abs(xs)**2, axis=1),
}
target_stats = {"none": power_stat, "bf": power_statbf, "mf": power_statmf, "mfbf": power_statmfbf}
mgf_pdfs = {"none": (t, pdf_0, pdf_1), "bf": (trb, pdf_0_rb, pdf_1_rb), "mf": (tmf, pdf_0_mf, pdf_1_mf), "mfbf": (tmfbf, pdf_0_mfbf, pdf_1_mfbf)}
for proc in noise_stats:
    plt.figure("Static RCS, "+proc)
    t1, x1, _ = plt.hist(target_stats[proc], density=True, bins=50, alpha=0.2, label="t=1")
    t2, x2, _ = plt.hist(noise_stats[proc], density=True, bins=50, alpha=0.2, label="t=0")
    plt.plot(mgf_pdfs[proc][0], mgf_pdfs[proc][1], 'x', label="MGF t=0")
    plt.plot(mgf_pdfs[proc][0], mgf_pdfs[proc][2], 'x', label="MGF t=1")
    plt.legend()
    plt.savefig(os.path.join(figdir, "static_hist_"+proc+str(plot_l)+".pdf"))
    save_to_txt(np.stack((t1, x1[:len(x1)-1], t2, x2[:len(x1)-1])), "static_hist_"+proc+str(beta[plot_l]), label=['bin1', 'v1', 'bin2', 'v2'])

labels = ["none", "BF", "MF", "MFBF"]
save_to_txt(np.concatenate((pf.reshape(1, -1), rate_detect, rate_detect_theo)), "rate_detect_static_"+str(plot_l),
            ["Pf"]+["Pd_"+l for l in labels]+["Pd_theo_"+l for l in labels])

plt.figure()
for i, l in enumerate(labels):
    plt.semilogx(pf, rate_detect[i], label=l)
    plt.semilogx(pf, rate_detect_theo[i], "--", label=l+" (MGF)")
plt.xlabel("Pf")
plt.ylabel("Pd")
plt.legend()
plt.grid()
plt.savefig(os.path.join(figdir, "rate_detect_static_"+str(plot_l)+".pdf"))
