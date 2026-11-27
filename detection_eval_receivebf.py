"""Receive beamforming, independent RCS f_l: Fig. 5 (middle), Fig. 8 ("BF") and Fig. 9.

The target is located at theta = 0; receive BF is performed towards theta_hat = <angle> (degrees),
so angle != 0 models a beam misalignment (Fig. 9). The detector is given by Eq. (32) and the
MGF by Tab. II (independent RCS, receive BF), with the BF gain b_theta of Eq. (35).

Usage: python detection_eval_receivebf.py [beta_index] [angle]
    beta_index: 10 -> 16-QAM (default), 0 -> constant modulus; angle: misalignment in degrees (default 0)

Output (figures/<timestamp>/):
    pd_mgf_<beta_index>rbf<angle>.txt   PDFs from the MGF
    hist_data<beta_index>rbf.txt        histograms of D_BF for t=1 and t=0
    rate_detect_bf<angle>.txt           simulated and theoretical detection rate over Pf
"""
import os
import sys
from Autoencoder.functions import *
from mpmath import invertlaplace
from scipy.stats import chi2

torch.set_default_device(device)
logging.info("detection_eval_receivebf.py")

cache_dir = os.path.join("results", "detect_mgf")
os.makedirs(cache_dir, exist_ok=True)

K = 16  # antennas


def CFAR_detect_bf(sigIN, N_valid, noise, Pf, n):
    """Detector after receive BF, Eq. (32). sigIN: (N_valid x 1 x n), noise: noise variance after BF."""
    sig_power = np.sum(np.sum(np.abs(np.reshape(sigIN, (N_valid, n, -1)))**2, axis=1), axis=1)
    threshold = noise/2*float(chi2.ppf(1-Pf, n*2))
    detect = (sig_power > threshold)
    return detect, sig_power, threshold


SNR_s = 10.0**(-5/10)  # sigma_s^2/sigma_ns^2 = -5 dB
sigma_s = np.sqrt(1)
sigma_ns = 1/np.sqrt(SNR_s)

M = torch.tensor([16]).to(device)
qam = QAM_encoder(M)
beta = np.linspace(0, 1, 11, endpoint=True)
pf = 10**np.linspace(-8, 0, 72, endpoint=True)

plot_l = int(sys.argv[1]) if len(sys.argv) > 1 else 10
angle = int(sys.argv[2]) if len(sys.argv) > 2 else 0
print("beta =", beta[plot_l], " misalignment =", angle, "deg")

N_valid = 100000
cpr = [15]  # N_block
syms = torch.randint(16, (cpr[0], N_valid)).reshape(N_valid, cpr[0])  # new QAM sequence for every observation
s_cm = np.exp(1j*np.random.uniform(-np.pi, np.pi, (cpr[0], N_valid)))
signal = qam.forward(syms).detach().cpu().numpy()*np.sqrt(beta[plot_l]) + s_cm.T*np.sqrt(1-beta[plot_l])
cl = np.abs(signal)**2  # |c_l|^2

# receive beamformer towards theta_hat (the target is at theta = 0) and BF gain |b_theta|, Eq. (35)
phi_bf = np.pi/180*(angle)
receive_bf = np.exp(1j*np.pi*np.sin(phi_bf)*np.arange(K)).reshape(1, -1, 1)
b = np.abs(np.sum(receive_bf))


### MGFs (Tab. II, independent RCS, receive BF), averaged over 50 transmit sequences
def MGF_signal_plus_noise(s):
    return np.mean(np.prod(1/(1+(K*sigma_ns**2+b**2*sigma_s**2*cl[0:50])*s), axis=1), axis=0)


def MGF_signal_plus_noise0(s):
    return ((1/(1+K*sigma_ns**2*s))**(cpr[0]))


def detect_pdf_eval():
    t = np.linspace(1, 25000, 5000)
    pdf_0 = [invertlaplace(MGF_signal_plus_noise0, ti, method='dehoog') for ti in t]
    pdf_1 = [invertlaplace(MGF_signal_plus_noise, ti, method='dehoog') for ti in t]
    return t, pdf_0, pdf_1


cache_file = os.path.join(cache_dir, "pdf_detect_bf"+str(plot_l)+"_"+str(angle)+".npy")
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
save_to_txt(np.stack((t, pdf_0, pdf_1)), "pd_mgf_"+str(plot_l)+"rbf"+str(angle), label=["p", "t0", "t1"])

rate_detect = np.zeros(len(pf))
rate_detect_theo = np.zeros(len(pf))

### Monte Carlo simulation
noise = ((np.random.randn(N_valid*cpr[0]*K)+1j*np.random.randn(N_valid*cpr[0]*K))*sigma_ns/np.sqrt(2)).reshape(N_valid, K, cpr[0])
rcs = ((np.random.randn(N_valid*cpr[0])+1j*np.random.randn(N_valid*cpr[0]))*1/np.sqrt(2)).repeat(K).reshape(N_valid, cpr[0], K).mT
# receive BF: sum over the antennas weighted with the beamformer
signaln = np.sum((signal.repeat(K).reshape(N_valid, cpr[0], K).mT*rcs + noise)*receive_bf, axis=1).reshape(N_valid, 1, cpr[0])
noise_rec = np.sum(np.abs(np.sum(noise*receive_bf, axis=1))**2, axis=1)

for k in range(len(pf)):
    detect, power_stat, th = CFAR_detect_bf(signaln, N_valid, 1/SNR_s*K, pf[k], cpr[0])
    rate_detect[k] = np.sum(detect)/N_valid
    ti = np.argmin(np.abs(t-th))
    rate_detect_theo[k] = np.trapezoid(pdf_1[ti:], t[ti:])

### histograms of the detector statistic (Fig. 5)
plt.figure()
t1, x1, _ = plt.hist(power_stat, density=True, bins=50, alpha=0.2, label="t=1")
t2, x2, _ = plt.hist(noise_rec, density=True, bins=50, alpha=0.2, label="t=0")
plt.plot(t, pdf_0, 'x', label="MGF t=0")
plt.plot(t, pdf_1, 'x', label="MGF t=1")
plt.legend()
plt.savefig(os.path.join(figdir, "hist_bf"+str(plot_l)+".pdf"))
save_to_txt(np.stack((t1, x1[:len(x1)-1], t2, x2[:len(x1)-1])), "hist_data"+str(plot_l)+"rbf", label=['bin1', 'v1', 'bin2', 'v2'])

save_to_txt(np.stack((pf, rate_detect, rate_detect_theo)), "rate_detect_bf"+str(angle), ["Pf", "Pd", "Pd_theo"])

plt.figure()
plt.semilogx(pf, rate_detect, label="simulation")
plt.semilogx(pf, rate_detect_theo, "--", label="MGF")
plt.xlabel("Pf")
plt.ylabel("Pd")
plt.legend()
plt.grid()
plt.savefig(os.path.join(figdir, "rate_detect_bf"+str(angle)+".pdf"))
