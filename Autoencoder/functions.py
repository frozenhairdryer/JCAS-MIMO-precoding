"""Signal processing helpers: modulation, channels, detectors, metrics and plotting."""
from imports import *
from scipy.stats import chi2


def apply_cpr_mask(received_rad, cpr, cpr_max, N_valid, k_total):
    """Apply the per-observation snapshot mask to the raw radar receive signal.

    Each observation n uses cpr[n] <= cpr_max snapshots (N_block in the paper);
    the remaining snapshots are set to zero.

    Args:
        received_rad: (N_valid*cpr_max, k_total) complex tensor, observation-major
                      (observation n occupies rows n*cpr_max ... n*cpr_max+cpr_max-1)
        cpr:          (N_valid, 1) tensor with the number of valid snapshots per observation
        cpr_max:      maximum number of snapshots per observation
        N_valid:      number of observations
        k_total:      total number of antennas (kx*ky)
    Returns:
        x_i: (N_valid, k_total, cpr_max) masked receive signal
    """
    mask = torch.arange(cpr_max, device=received_rad.device)[None, :] < cpr
    rad_cube = torch.reshape(received_rad, (N_valid, cpr_max, k_total))
    return (rad_cube * mask[..., None]).permute(0, 2, 1)


def gray_code(M):
    """Return the (M x log2(M)) binary reflected Gray code as a float tensor."""
    M = torch.tensor(int(M)).to(device)
    Mi = torch.pow(2, torch.ceil(torch.log2(M))).type(torch.int)
    code_matrix = torch.zeros((Mi, torch.ceil(torch.log2(Mi)).type(torch.int)))
    for i in range(int(torch.ceil(torch.log2(Mi)))):
        sequence = torch.concat((torch.zeros(2**i), torch.ones(2**i)))
        code_matrix[:2**(i+1), i] = sequence
        if i > 0:
            v = torch.flip(code_matrix[:2**(i), :i], dims=[0])
            code_matrix[2**(i):2**(i+1), :i] = v
    return code_matrix[:M, :]


class QAM_encoder(nn.Module):
    """Square M-QAM mapper with Gray labeling and unit average power.

    forward(idx) maps symbol indices to complex constellation points,
    coding() returns the bit labels of all M symbols (M x log2(M)).
    """
    def __init__(self, M):
        super(QAM_encoder, self).__init__()
        m = int(torch.ceil(torch.sqrt(M)).to(device))  # points per dimension
        rows = torch.arange(1, m+1, 1).to(device) - (m+1)/2
        cols = torch.arange(1, m+1, 1).to(device) - (m+1)/2

        symbols = torch.zeros((m, m), dtype=torch.complex64).to(device)
        symbols += cols.repeat(1, m).reshape(m, m)
        symbols += 1j*rows.repeat(1, m).reshape(m, m).T
        power = torch.mean(torch.abs(symbols)**2).to(device)

        # Gray code per dimension: in-phase bits change along a row, quadrature bits between rows
        codex = gray_code(m).repeat(m, 1).to(device)
        codey = torch.zeros_like(codex).to(device)
        for l in range(m):
            codey[l*m:(l+1)*m, :] = codex[l]
        self.code = torch.concat((codex, codey), dim=1).to(device)
        self.symbols = (symbols/torch.sqrt(power)).reshape(m*m)
        self.M = M
        self.enctype = "QAM"

    def forward(self, idx, noise=None):
        encoded = self.symbols[idx.detach().cpu()]
        return encoded.to(device)

    def coding(self):
        return self.code


def SER(decoded_bits, sent_bits):
    """Hard-decision symbol error rate: a symbol is in error if any of its bits is wrong.

    Args:
        decoded_bits (N x log2(M)): hard decided bits
        sent_bits (N x log2(M)): transmitted bits
    """
    return torch.mean(torch.any(decoded_bits.type(torch.float32) != sent_bits.type(torch.float32), dim=1).type(torch.float32))


def BER(predictions, valid_binary, m):
    """Hard-decision bit error rate per bit position.

    Args:
        predictions (N x log2(M)): hard decided bits
        valid_binary (N x log2(M)): transmitted bits
        m: modulation order (unused, kept for interface compatibility)
    Returns:
        ber (log2(M)): bit error rate for each bit position
    """
    return torch.mean((predictions.type(torch.float32) != valid_binary.type(torch.float32)).type(torch.float64), axis=0)


def GMI(M, my_outputs, mylabels):
    """Bit-wise generalized mutual information (per bit position).

    Args:
        M (int): number of modulation symbols
        my_outputs (N x log2(M)): decoder output logits (LLRs)
        mylabels (N x log2(M)): transmitted bits
    Returns:
        gmi (log2(M)): GMI per bit position; sum for the GMI per symbol
    """
    bitnum = int(torch.log2(M))
    gmi = torch.zeros(bitnum, device=my_outputs.device)
    sf = torch.nn.Softplus()  # numerically stable log(1+exp(.))
    for bit in range(bitnum):
        X = 2 * mylabels[:, bit] - 1
        z = -X * my_outputs[:, bit]
        gmi[bit] = 1 - torch.mean(sf(z) / np.log(2))
    return gmi


def rayleigh_channel(sigIN, sigma_c, sigma_n):
    """Flat Rayleigh fading channel with AWGN.

    Args:
        sigIN: complex input signal (already projected onto the UE direction)
        sigma_c: standard deviation of the fading coefficient beta ~ CN(0, sigma_c^2)
        sigma_n: AWGN standard deviation (per sample)
    Returns:
        sigOUT: received signal
        beta: fading coefficient of each sample
    """
    beta = ((torch.randn(len(sigIN))+1j*torch.randn(len(sigIN))).to(device)*sigma_c/np.sqrt(2)).type(torch.complex64).to(device)
    sigOUT = sigIN.permute(torch.arange(sigIN.ndim - 1, -1, -1)) * beta
    noise = torch.squeeze(sigma_n)/np.sqrt(2)*(torch.randn(sigOUT.size())+1j*torch.randn(sigOUT.size())).to(device)
    sigOUT += noise
    return torch.squeeze(sigOUT), beta


def two_path_channel(sigIN, sigma_c, sigma_n):
    """Channel of UE1 with an additional path via the sensing target (one-tap model, Eq. (3)).

    Args:
        sigIN (N x 2): column 0: signal towards UE1, column 1: signal towards the sensing target
        sigma_c (2,): sigma_c[0]: std of the Rayleigh fading coefficient of the direct path,
                      sigma_c[1]: magnitude |h_target| of the target path (uniformly distributed phase)
        sigma_n: AWGN standard deviation
    Returns:
        sigOUT: received signal
        (beta, beta_sens): coefficients of the direct and the target path
    """
    beta = ((torch.randn(len(sigIN))+1j*torch.randn(len(sigIN))).to(device)*sigma_c[0]/np.sqrt(2)).type(torch.complex64).to(device)
    beta_sens = sigma_c[1]*torch.exp(1j*2*np.pi*torch.rand(len(sigIN)))

    sigOUT = sigIN[:, 0] * beta + beta_sens*sigIN[:, 1]
    noise = torch.squeeze(sigma_n)/np.sqrt(2)*(torch.randn(sigOUT.size())+1j*torch.randn(sigOUT.size())).to(device)
    sigOUT += noise
    return torch.squeeze(sigOUT), (beta, beta_sens)


def CFAR_detect_train(sigIN, N_valid, noise, Pf, cpr):
    """Power detector, Eq. (7), as differentiable soft decision for training.

    Returns the distance of the normalized received power to the chi-squared threshold
    for false alarm rate Pf (> 0: target detected). The threshold depends on the
    number of snapshots cpr of each observation.
    """
    k = sigIN.shape[1]
    cpr_max = torch.max(cpr)
    sig_power = torch.sum(torch.sum(torch.abs(torch.reshape(sigIN, (N_valid, cpr_max, -1)))**2, axis=1), axis=1)/(0.5*noise.reshape(-1)**2)

    c = np.arange(cpr_max.detach().cpu().numpy())+1
    threshold = torch.tensor(chi2.ppf(1-Pf, c*k*2), device=device)
    threshold2 = threshold[cpr.to(torch.int)-1].reshape(-1)
    return sig_power - threshold2


def CFAR_detect_train_sw(sigIN, N_valid, noise, Pf, cpr, xs, K=16):
    """Power detector with sample weighting, Eq. (31), with the heuristic noise-only threshold of Sec. IV-A2:

        D_SW = sum_l w_l sum_k |z_kl|^2  >  w_mean * sigma_ns^2/2 * Q_chi2(2 K N_block)(1 - Pf),

    with w_l = |c_l|^2/(sigma_ns^2 + K |c_l|^2) (sigma_s^2 = 1) and w_mean the average weight of the
    N_block valid snapshots of the observation. The threshold is exact for equal weights; for varying
    weights the false alarm rate is slightly above Pf.

    Args:
        sigIN (N_valid x K x cpr_max): received sensing signal (snapshots beyond cpr set to zero)
        noise (N_valid,): sensing noise standard deviation
        cpr (N_valid x 1): number of valid snapshots N_block of each observation
        xs (N_valid x cpr_max): amplitude |c_l| of the signal assumed at the target
            (in run_system: the amplitude |x_u,l| of one transmit stream u, since the AoA is unknown)
    Returns:
        detect: (statistic - threshold)/w_mean (> 0: target detected)
        sig_power: weighted detection statistic D_SW divided by w_mean
    """
    cpr_max = torch.max(cpr)
    valid = (torch.arange(cpr_max, device=sigIN.device)[None, :] < cpr).float()  # (N_valid x cpr_max)
    # normalize c_l to unit mean power over the batch (removes the transmit beamforming gain),
    # i.e. the weights only depend on the power variation of the transmit sequence
    xs = xs / torch.sqrt(torch.sum(torch.abs(xs)**2*valid)/torch.sum(valid))
    factor = torch.abs(xs)**2/(noise.reshape(N_valid, 1)**2+K*torch.abs(xs)**2)*valid  # w_l
    w_mean = torch.sum(factor, axis=1)/torch.sum(valid, axis=1)

    # dividing D_SW by w_mean is equivalent to multiplying the threshold by w_mean
    sig_power = torch.sum(torch.sum(torch.abs(sigIN)**2*factor.reshape(N_valid, 1, cpr_max), axis=1), axis=1)/w_mean

    c = np.arange(cpr_max.detach().cpu().numpy())+1
    threshold = (0.5*noise.reshape(-1)**2)*torch.tensor(chi2.ppf(1-Pf, c*K*2), device=device)[cpr.to(torch.int)-1].reshape(-1)
    return sig_power - threshold, sig_power


def radar_channel_swerling1(sigIN, sigma_s, sigma_n, k_antenna, phi_valid=0, target=torch.tensor([1])):
    """Monostatic sensing channel, Eq. (6).

    Note: a new RCS f ~ CN(0, sigma_s^2) is drawn for every row of sigIN, i.e. for every
    snapshot. Along the observation window this corresponds to an independent RCS
    (Swerling-2-type fluctuation), despite the function name.

    Args:
        sigIN (N x K): transmit signal at the antennas (after precoding)
        sigma_s: standard deviation of the RCS
        sigma_n (N,): AWGN standard deviation
        k_antenna (kx, ky): number of antennas of the transmit/receive array
        phi_valid (N x 2 x max_target): azimuth/elevation of the targets
        target (N x max_target): 1 if the target is present
    Returns:
        sigOUT (N x K): received signal
        target: target presence (unchanged)
    """
    k_dim = torch.prod(torch.tensor(k_antenna)).to(device)
    sent = (torch.zeros(sigIN.size()[0], k_dim)+0j).to(device)
    max_targ = phi_valid.size()[2]
    alpha = ((torch.randn(sigIN.size()[0], max_targ).to(device)+1j*torch.randn(sigIN.size()[0], max_targ))*sigma_s/np.sqrt(2)).type(torch.complex64).to(device)*target
    for targ in range(max_targ):
        aTX_RX = radiate(k_antenna[0].to(device), phi_valid[:, 0, targ].to(device), k_antenna[1].to(device), phi_valid[:, 1, targ]).to(device)  # (N x K)
        # a_RX * (a_TX^T y) * f; computed as a vector times a scalar per sample (no K x K matrix per sample)
        c = torch.sum(aTX_RX*sigIN, dim=1, keepdim=True)  # a_TX^T y, signal at the target
        sent += aTX_RX*c*torch.unsqueeze(alpha[:, targ], 1)
    sigOUT = sent+torch.unsqueeze(sigma_n, 1)/np.sqrt(2)*(torch.randn((sigIN.size()[0], k_dim))+1j*torch.randn((sigIN.size()[0], k_dim))).to(device)
    del sent
    return torch.squeeze(sigOUT), target


def radiate(kx, phix, ky=1, phiy=torch.tensor([np.pi/2], device=device)):
    """Steering vectors a(phi) of a kx x ky array with half-wavelength spacing.

    phix is the azimuth angle; phiy the elevation (pi/2 for a ULA in the horizontal plane).
    Returns a (len(phix) x kx*ky) tensor.
    """
    kx_a = torch.arange(kx, device=device)+1
    ky_a = torch.arange(ky, device=device)+1
    radiatedx = torch.exp(1j*np.pi*torch.kron(torch.unsqueeze(kx_a, 1), torch.unsqueeze(torch.sin(phix)*torch.sin(phiy), 0)))
    radiatedy = torch.exp(1j*np.pi*torch.kron(torch.unsqueeze(torch.cos(phiy), 1), ky_a))
    radiated = (torch.unsqueeze(radiatedx.T, 2) * torch.unsqueeze(radiatedy, 1))
    radiated = torch.reshape(radiated, (radiated.size()[0], -1))
    return radiated


def save_to_txt(x_in, s="name", label='signal'):
    """Save the rows of x_in as space separated columns to <figdir>/<s>.txt (pgfplots format).

    Args:
        x_in (num_columns x num_rows): data; each row of x_in becomes one column in the file
        s (str): file name without extension
        label (list of str): column headers
    """
    result = [l+" " for l in label]
    result.append("\n")
    x_in = np.transpose(x_in)
    for l in x_in:
        for t in l:
            result.append(str(t)+" ")
        result.append("\n")
    with open(os.path.join(figdir, str(s)+'.txt'), 'w') as f:
        f.writelines(result)


def plot_training(SERs, BERs, M, const, gmi_exact, direction, detect_error, stage=None, namespace="", antennas=(16, 1)):
    """Plot the training progress into <figdir> (diagnostic plots, not part of the paper).

    Args:
        SERs (epochs x num_ue): symbol error rates on the validation set
        BERs (epochs x log2(M) x num_ue): bit error rates on the validation set
        M: modulation order
        const (M x num_ue): constellations of all UEs
        gmi_exact (epochs x log2(M) x num_ue): bit-wise GMI
        direction (1 x K x num_streams): precoding matrix V
        detect_error ([Pd list, Pf list]): detection and false alarm rate per epoch
    """
    print('Minimum mean SER obtained:' + str(np.min(SERs, axis=0)) + '(epochs ' + str(np.argmin(SERs, axis=0)) + ' out of %d)' % len(SERs))
    print('GMI after last epoch: %1.5f' % np.sum(gmi_exact[-1]))

    plt.figure("SERs "+str(stage), figsize=(3.5, 3.5))
    plt.plot(SERs, marker='.', linestyle='--', markersize=2)
    plt.xlabel('epoch no.')
    plt.ylabel('SER')
    plt.grid(visible=True, which='both')
    plt.title('SER on Validation Dataset')
    plt.savefig(os.path.join(figdir, "Sers"+str(stage)+namespace+".pdf"))

    plt.figure("BERs "+str(stage), figsize=(3.5, 3.5))
    plt.plot(torch.mean(BERs, axis=1).detach().cpu().numpy(), marker='.', linestyle='--', markersize=2)
    plt.xlabel('epoch no.')
    plt.ylabel('BER')
    plt.grid(visible=True, which='both')
    plt.title('BER on Validation Dataset')
    plt.savefig(os.path.join(figdir, "Bers"+str(stage)+namespace+".pdf"))

    # stacked bit-wise GMI per UE
    for i in range(gmi_exact.shape[2]):
        plt.figure("GMIs "+str(stage)+str(i), figsize=(3, 2.5))
        for num in range(len(gmi_exact[0, :])):
            if num == 0:
                t = gmi_exact[:, num, i].copy()
                plt.fill_between(np.arange(len(t)), t, alpha=0.4)
            else:
                plt.fill_between(np.arange(len(t)), t, (t+gmi_exact[:, num, i]), alpha=0.4)
                t += gmi_exact[:, num, i]
        plt.plot(t, label='GMI')
        plt.xlabel('epoch no.')
        plt.ylabel('GMI')
        plt.grid(visible=True, which='both')
        plt.title('GMI on Validation Dataset')
        plt.savefig(os.path.join(figdir, "gmis"+str(stage)+namespace+str(i)+".pdf"))

    # constellations with bit labels
    constellations = np.asarray(const)
    mapping = QAM_encoder(M).to(device).coding()
    bitmapping = ["".join(str(int(mapping[l, i].detach().cpu().numpy())) for i in range(mapping.size()[1])) for l in range(mapping.size()[0])]
    for s in range(constellations.shape[1]):
        plt.figure("constellation "+str(s)+str(stage), figsize=(5, 5))
        plt.scatter(np.real(constellations[:, s]), np.imag(constellations[:, s]), c=range(int(M)), cmap='tab20', s=50)
        for i in range(len(constellations)):
            plt.annotate(bitmapping[i], (np.real(constellations)[i, s], np.imag(constellations)[i, s]))
        plt.axis('scaled')
        plt.xlabel(r'$\Re\{r\}$')
        plt.ylabel(r'$\Im\{r\}$')
        plt.xlim((-1.5, 1.5))
        plt.ylim((-1.5, 1.5))
        plt.grid(visible=True, which='both')
        plt.savefig(os.path.join(figdir, "constellation"+str(stage)+namespace+".pdf"))

    # beam pattern of each precoder column (UEs and sensing stream)
    phi = np.arange(-np.pi, np.pi, np.pi/180)
    a_phi = radiate(antennas[0], torch.tensor(phi, device=device), antennas[1]).detach().cpu().numpy().T
    E_phi = np.squeeze(10*np.log10(np.abs(direction.detach().cpu().numpy().mT @ a_phi)**2+1e-9), 0).mT
    plt.figure("Beampattern Horizontal", figsize=(5, 3))
    plt.plot(phi*180/np.pi, E_phi, label=" stage "+str(stage))
    plt.xlabel("Angle (deg) horizontal")
    plt.ylabel("radiated Power (dB)")
    plt.xlim(-90, 90)
    plt.legend()
    plt.grid(visible=True)
    plt.savefig(os.path.join(figdir, "E_phi_h"+namespace+".pdf"))

    s = np.zeros((1+direction.shape[2], len(phi)))
    s[0] = phi*180/np.pi
    s[1:] = E_phi.mT
    save_to_txt(s, "beampattern", ["angles"]+["Ephi"+str(i) for i in range(direction.shape[2])])

    plt.figure("detection error")
    plt.plot(detect_error[0], marker='.', linestyle='--', markersize=2, label="detection prob "+str(stage))
    plt.plot(detect_error[1], marker='.', linestyle='--', markersize=2, label="False alarm rate "+str(stage))
    plt.xlabel('epoch no.')
    plt.ylabel(r'$P$')
    plt.grid(visible=True, which='both')
    plt.legend(loc=2)
    plt.title('Detection probability on Validation Dataset')
    plt.savefig(os.path.join(figdir, "PeDetect"+namespace+".pdf"))
