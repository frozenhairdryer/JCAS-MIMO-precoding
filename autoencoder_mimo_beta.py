"""Evaluate trained precoders for varying target interference |h_target| (Figs. 10, 11, 12).

For each model (S_CM, S_QAM+CM, S_QAM) and each value of |h_target| the system is simulated
with N_block = 15 snapshots and the following data is saved to figures/<timestamp>/:
    beampattern_<case>.txt     beam pattern |a(phi)^T v_u|^2 (linear) of each stream (Fig. 10)
    betasweep_BER_<case>.txt   BER of both UEs if a target is present in [10 deg, 20 deg] (Fig. 11)
    betasweep_BMI_<case>.txt   corresponding bit-wise mutual information
    betasweep_Pd_<case>.txt    detection / false alarm rate of the power detector and with
                               sample weighting (Fig. 12)

Sample weighting considers only the streams that can illuminate a target in the sensing area:
    S_CM:      x_s
    S_QAM+CM:  x_1 (UE1) and x_s
    S_QAM:     all streams (x_1, x_2)

Usage: python autoencoder_mimo_beta.py [--models models/S_CM.pt ...] [--N_valid 100000]
"""
import argparse
import os
from Autoencoder.NN_classes import *
from Autoencoder.functions import *
from Autoencoder.training_routine import system_runner

torch.set_default_device(device)
logging.info("Running autoencoder_mimo_beta.py")

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", default=["models/S_CM.pt", "models/S_QAM_CM.pt", "models/S_QAM.pt"])
parser.add_argument("--N_valid", type=int, default=100000, help="number of observations per |h_target| value")
args = parser.parse_args()

# Evaluation SNRs. The sensing SNR is -5 dB. (-3dB are subtracted for both SNR to offset the beamforming gain)
SNR_s = 10**(torch.tensor([(-5-3)/10]))
SNR_c = 10**(torch.tensor([(20-3)/10]))  # SNR_c = 10 dB (sigma_nc^2 = 0.1, Sec. VI)

beta = [0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
        0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1]  # values of |h_target|
num_ues = 2
N_valid = args.N_valid
cpr = 15  # N_block
M = torch.tensor([16]).to(device)


# streams considered by sample weighting (0: x_1, 1: x_2, 2: x_s), see the docstring; None: all streams
SW_STREAMS = {"S_CM": [2], "S_QAM_CM": [0, 2], "S_QAM+CM": [0, 2], "S_QAM": None}


def evaluate(NNs, sens_beam, beta_c, processing, sw_streams=None):
    """Simulate N_valid observations and return BER/GMI of both UEs and [Pd, Pf] of the detector."""
    system = system_runner(M, SNR_s, SNR_c, train_params=[0, 0, 0, cpr, cpr], NNs=NNs, num_ue=num_ues,
                           sens_beam=sens_beam, N_valid=N_valid, beta_c=beta_c, D_processing=processing,
                           sw_streams=sw_streams)
    with torch.no_grad():
        decoded, batch_cw, t_NN, target, phi_valid, modulated, detect_bm = system.run_system(
            train=False, cpr=[cpr, cpr], SNR_s=SNR_s.repeat(2), SNR_c=SNR_c.repeat(2))
        # communication performance only for samples in which the target interferes with UE1
        d1 = phi_valid[:, 0, :] > 10*np.pi/180
        d = torch.squeeze(torch.nonzero((target*d1).repeat_interleave(cpr).type(torch.int)))
        ber = np.zeros(num_ues)
        bmi = np.zeros(num_ues)
        for i in range(num_ues):
            bmi[i] = torch.sum(GMI(M, decoded[i][d], batch_cw[i][d])).detach().cpu().numpy()
            decoded_hard = torch.round(torch.sigmoid(decoded[i][d])).type(torch.int16).to(device)
            ber[i] = torch.mean(BER(decoded_hard, batch_cw[i][d], M))
    return ber, bmi, detect_bm.detach().cpu().numpy(), system


for path in args.models:
    NNs, sbeam = load_models(path, num_ues)
    case = os.path.splitext(os.path.basename(path))[0]
    variant = torch.load(path, map_location="cpu").get("case", "")
    if variant not in SW_STREAMS:
        logging.info("%s: unknown variant '%s', sample weighting uses all streams" % (path, variant))
    sw_streams = SW_STREAMS.get(variant)
    logging.info("%s (%s): sample weighting with streams %s" % (path, variant, "all" if sw_streams is None else sw_streams))
    validation_BER = np.zeros((len(beta), num_ues))
    BMI_all = np.zeros((len(beta), num_ues))
    detect = np.zeros((len(beta), 4))  # Pd, Pf (power detector), Pd, Pf (sample weighting)

    for l in range(len(beta)):
        # power detector
        validation_BER[l], BMI_all[l], bm, system = evaluate(NNs, sbeam, beta[l], None)
        detect[l, 0:2] = bm[0:2]
        # sample weighting: maximum over one statistic per candidate stream, threshold calibrated for Pf = 0.01
        _, _, bm, _ = evaluate(NNs, sbeam, beta[l], "sw", sw_streams)
        detect[l, 2:4] = bm[0:2]
        print(case, "htarget=%.2f  BER=%s  Pd=%.4f  Pd_SW=%.4f" % (beta[l], validation_BER[l], detect[l, 0], detect[l, 2]))

    # beam pattern of the trained precoder (does not depend on |h_target|)
    with torch.no_grad():
        direction = system.beam(np.pi/180*torch.tensor([[-20.0, 20.0, 50, 70]]))
    phi = np.arange(-np.pi, np.pi, np.pi/180)
    a_phi = radiate(system.beam.kx, torch.tensor(phi, device=device), system.beam.ky).detach().cpu().numpy().T
    E_phi = np.squeeze(np.abs(direction.detach().cpu().numpy().mT @ a_phi)**2+1e-9, 0).mT
    E_phi_sum = np.sum(E_phi, axis=1)  # mean radiated power E|a^T V x|^2 for independent unit-power streams
    n_streams = num_ues+sbeam
    s = np.zeros((2+n_streams, len(phi)))
    s[0] = phi*180/np.pi
    s[1:n_streams+1] = E_phi.mT
    s[n_streams+1] = E_phi_sum
    save_to_txt(s, "beampattern_"+case, ["angles"]+["Ephi"+str(i) for i in range(n_streams)]+["sum"])

    save_to_txt(np.vstack((beta, validation_BER.T)), "betasweep_BER_"+case, ["beta"]+["BER"+str(j) for j in range(num_ues)])
    save_to_txt(np.vstack((beta, BMI_all.T)), "betasweep_BMI_"+case, ["beta"]+["BMI"+str(j) for j in range(num_ues)])
    save_to_txt(np.vstack((beta, detect.T)), "betasweep_Pd_"+case,
                ["beta", "Pd", "Pf", "Pd_sw", "Pf_sw"])

    plt.figure("BER")
    for i in range(num_ues):
        plt.plot(beta, validation_BER[:, i], label=case+" UE"+str(i+1))
    plt.figure("Detection rate")
    plt.plot(beta, detect[:, 0], label=case)
    plt.plot(beta, detect[:, 2], '--', label=case+" SW")
    plt.figure("Beam pattern")
    plt.plot(phi*180/np.pi, 10*np.log10(E_phi), label=[case+" "+str(i) for i in range(n_streams)])

plt.figure("BER")
plt.xlabel("|h_target|")
plt.ylabel("BER")
plt.yscale('log')
plt.legend()
plt.grid()
plt.savefig(os.path.join(figdir, "BER_betasweep.pdf"))
plt.figure("Detection rate")
plt.xlabel("|h_target|")
plt.ylabel("Detection rate")
plt.legend()
plt.grid()
plt.savefig(os.path.join(figdir, "Pd_betasweep.pdf"))
plt.figure("Beam pattern")
plt.xlabel("Angle (deg)")
plt.ylabel("BF gain (dB)")
plt.xlim(-90, 90)
plt.ylim(-30, 15)
plt.legend()
plt.grid()
plt.savefig(os.path.join(figdir, "beampatterns.pdf"))
logging.info("Simulation finished!")
