"""End-to-end training of the MU-MIMO JCAS system (Sec. VI-A of the paper).

The transmitter maps the bits of each UE onto 16-QAM symbols and, optionally, adds a
constant-modulus sensing signal x_s. A precoder NN (Beamformer) computes the precoding
matrix V. The communication receivers are NN demappers after MMSE equalization; the
sensing receiver is a power detector (optionally with sample weighting).
"""
import copy
from imports import *
from functions import *
from NN_classes import *

# sensing SNR sigma_s^2/sigma_ns^2 of the evaluation in autoencoder_mimo_beta.py (-9 dB); the detection rate at this
# SNR is reported after every training epoch in addition to the validation at the highest training SNR
SNR_S_EVAL = torch.tensor([10**(-9/10)])


def train_network(M=16, SNR_s=[1, 1], SNR_c=[100, 200], train_params=[50, 100, 0.01, 1, 1], weight_sens=0.1,
                  max_target=1, stage=None, NNs=None, plotting=True, namespace="", num_ue=2, beta_corr=0,
                  detect_processing=None, sens_beam=1, select_best=True):
    """Train precoder and communication receivers.

    Args:
        M: number of constellation symbols (tensor)
        SNR_s: [min, max] sensing SNR (linear); a value is drawn uniformly per observation
        SNR_c: [min, max] communication SNR (linear); a value is drawn uniformly per sample
        train_params: [num_epochs, batches_per_epoch, learning_rate, N_block_min, N_block_max]
        weight_sens: weight w_s of the detection loss in Eq. (46)
        max_target: maximum number of targets (only 1 is used)
        stage: selects the loss function
            stage = 1: L_comm - min kappa  (pre-training, maximizes the 4th moment of the
                       illumination of the sensing area, Eq. (47))
            stage = 3: L_comm + L_detect - 0.1*min kappa
            None:      L_comm + L_detect, Eq. (46)
        NNs: [encoders, decoders, beamformer] to continue training, None to initialize new NNs
        plotting: save diagnostic plots of the training progress in figdir
        num_ue: number of UEs
        beta_corr: magnitude |h_target| of the interference of the sensing target at UE1
        detect_processing: None for the power detector, "sw" for sample weighting
        sens_beam: 1 to transmit an additional sensing signal x_s, 0 for no sensing signal (S_QAM)
        select_best: True: return the networks of the best epoch; False: return the networks after the last epoch

    Returns:
        enc, dec, beam: trained networks of the best epoch (minimum of SER - Pd + Pf on the validation set)
                        or, with select_best=False, of the last epoch
        validation_SERs, gmi_exact, det_error: validation metrics per epoch
    """
    k_a = [16, 1]  # antenna array (kx, ky)

    torch.set_default_device(device)

    num_epochs = int(train_params[0])
    batches_per_epoch = int(train_params[1])
    cpr_max = int(train_params[4])  # N_block
    learn_rate = train_params[2]

    logging.info("Running training in training_routine.py")
    logging.info("Maximum target number is %i" % max_target)
    logging.info("ws is %s" % str(weight_sens))
    logging.info("sensing beam %s" % str(sens_beam))

    sigmoid = torch.nn.Sigmoid()

    if NNs is None:
        enc = [QAM_encoder(M).to(device) for i in range(num_ue)]
        dec = [Decoder(M).to(device) for i in range(num_ue)]
        beam = Beamformer(kx=k_a[0], ky=k_a[1], n_ue=num_ue+sens_beam).to(device)
    else:
        enc = [QAM_encoder(M).to(device) for i in range(num_ue)]
        dec = NNs[1]
        beam = NNs[2]

    # One Adam optimizer per network
    optimizer = []
    for i in range(num_ue):
        optimizer.append(optim.Adam(dec[i].parameters(), lr=float(learn_rate)))
    optimizer.append(optim.Adam(beam.parameters(), lr=float(learn_rate)))

    bce_loss_target = nn.BCEWithLogitsLoss(reduction="none")

    validation_BER = torch.zeros((int(num_epochs), int(torch.log2(M)), num_ue))
    validation_SERs = torch.zeros((int(num_epochs), num_ue))
    det_error = [[], []]
    print('Start Training stage '+str(stage))
    logging.info("Start Training stage %s" % stage)

    bitnumber = int(torch.sum(torch.log2(M)))
    gmi_exact = torch.zeros((int(num_epochs), bitnumber, num_ue), device=device)

    system = system_runner(M, SNR_s, SNR_c, train_params, max_target, [enc, dec, beam], num_ue, sens_beam,
                           beta_c=beta_corr, D_processing=detect_processing)
    alph = 1  # fairness parameter alpha of the communication utility

    # Steering vectors of the sensing area [-20 deg, 20 deg] for the kurtosis term (Eq. (47))
    a_sens = radiate(beam.kx, torch.linspace(-20, 20, 40, device=device)*np.pi/180, beam.ky)

    for epoch in range(int(num_epochs)):
        # sums of the training loss and its terms over the batches of the epoch (logged as means)
        loss_sum = torch.zeros(4, device=device)  # [L, L_comm, L_detect, kappa]
        for step in range(int(batches_per_epoch)):
            decoded, batch_cw, t_NN, target, _, modulated, _ = system.run_system(train=True)
            closs = comm_loss_ra(decoded, batch_cw, alpha=alph)  # L_comm of Eq. (46), sum over the UEs
            # 4th moment of the signal at the least illuminated angle of the sensing area
            kappa = torch.min(torch.mean(torch.abs(a_sens @ modulated.mT)**4, axis=1))
            detect_loss = torch.mean(bce_loss_target(torch.squeeze(t_NN), torch.squeeze(target)))/np.log(2)
            if stage == 1:
                loss = (1-weight_sens)*closs - kappa
            elif stage == 3:
                loss = (1-weight_sens)*closs + weight_sens*detect_loss - kappa*0.1
            else:
                loss = (1-weight_sens)*closs + weight_sens*detect_loss

            loss_sum += torch.stack((loss, closs, detect_loss, kappa)).detach()

            loss.backward()
            for elem in optimizer:
                elem.step()
            for elem in optimizer:
                elem.zero_grad()

        loss_mean = (loss_sum/int(batches_per_epoch)).tolist()
        logging.info("Training loss of epoch %d (mean over %d batches): L = %f, L_comm = %f, L_detect = %f, kappa = %f"
                     % (epoch, int(batches_per_epoch), *loss_mean))

        # Validation at the highest SNR and with N_block = cpr_max
        with torch.no_grad():
            decoded, batch_cw, t_NN, target, _, _, _ = system.run_system(train=False, cpr=[cpr_max, cpr_max], SNR_c=SNR_c[1].repeat(2), SNR_s=SNR_s[1].repeat(2))
            # detection rate at the sensing SNR of the evaluation (Figs. 11, 12), reported only
            _, _, _, _, _, _, bm_eval = system.run_system(train=False, cpr=[cpr_max, cpr_max], SNR_c=SNR_c[1].repeat(2), SNR_s=SNR_S_EVAL.repeat(2))

            for i in range(num_ue):
                gmi_exact[epoch, :, i] = GMI(M, decoded[i], batch_cw[i])
                decoded_hard = torch.round(torch.sigmoid(decoded[i])).type(torch.int16).to(device)
                validation_SERs[epoch, i] = SER(decoded_hard, batch_cw[i])
                validation_BER[epoch, :, i] = BER(decoded_hard, batch_cw[i], M)

            t_hard = t_NN.type(torch.float)  # in validation mode t_NN already holds hard decisions
            prob_e_d = torch.sum(torch.squeeze(t_hard)*torch.squeeze(target))/torch.sum(torch.squeeze(target)).to(device)  # detection rate
            prob_f_d = torch.sum(torch.squeeze(t_hard)*(1-torch.squeeze(target)))/torch.sum(1-torch.squeeze(target)).to(device)  # false alarm rate

            logging.info('Detect Probability of radar detection after epoch %d: %f' % (epoch, prob_e_d))
            logging.info('False Alarm rate of radar detection after epoch %d: %f' % (epoch, prob_f_d))
            logging.info("Detection at SNR_s = %.1f dB after epoch %d: Pd = %f, Pf = %f"
                         % (10*np.log10(SNR_S_EVAL.item()), epoch, bm_eval[0], bm_eval[1]))
            det_error[0].append(prob_e_d.detach().cpu().numpy())
            det_error[1].append(prob_f_d.detach().cpu().numpy())

            logging.debug('Validation BER after epoch %d: ' % (epoch) + str(validation_BER[epoch]) + ' (loss %1.8f)' % (loss.detach().cpu().numpy()))
            logging.debug('Validation SER after epoch %d: ' % (epoch) + str(validation_SERs[epoch]) + ' (loss %1.8f)' % (loss.detach().cpu().numpy()))
            logging.info("GMI is: " + str(torch.sum(gmi_exact[epoch]).item()) + " bit after epoch %d (loss: %1.8f)" % (epoch, loss.detach().cpu().numpy()))

            # Best-epoch selection: low SER, high detection rate, low false alarm rate.
            # Deep copies are required since system.dec/beam keep being updated by the optimizers.
            loss_ev = (torch.sum(validation_SERs[epoch]) - prob_e_d + prob_f_d).item()
            if select_best and (epoch == 0 or loss_ev < loss_best):
                dec_best = copy.deepcopy(system.dec)
                beam_best = copy.deepcopy(system.beam)
                best_epoch, loss_best = epoch, loss_ev
                logging.info("New best epoch %d (selection metric %f)" % (epoch, loss_ev))

    if select_best:
        logging.info("Best epoch: %d" % best_epoch)
    else:
        dec_best, beam_best, best_epoch = system.dec, system.beam, int(num_epochs)-1
        logging.info("Best-epoch selection disabled, using the last epoch %d" % best_epoch)
    constellations = np.zeros((M, num_ue), dtype=np.complex128)
    for i in range(num_ue):
        constellations[:, i] = enc[i](torch.arange(int(M))).cpu().detach().numpy()
    logging.info("Constellation is: %s" % (str(constellations)))

    print('Training finished')
    logging.info('Training finished')
    logging.info("SER obtained: %s" % (str(validation_SERs)))
    logging.info("GMI obtained: %s" % str(np.sum(gmi_exact.detach().cpu().numpy(), axis=1)))

    if plotting:
        direction = beam_best(np.pi/180*torch.tensor([[-20.0, 20.0, 50, 70]]))
        plot_training(validation_SERs.cpu().detach().numpy(), validation_BER, M, constellations, gmi_exact.detach().cpu().numpy(),
                      direction, det_error, stage=stage, namespace=namespace, antennas=(beam.kx, beam.ky))
    return system.enc, dec_best, beam_best, validation_SERs, gmi_exact, det_error


class system_runner():
    """Simulates one batch of the MU-MIMO JCAS system of Fig. 1.

    Args:
        M: modulation order
        SNR_s, SNR_c: default [min, max] sensing / communication SNR (linear)
        train_params: see train_network; entries 3 and 4 give the range of N_block during training
        max_target: maximum number of targets (only 1 is used)
        NNs: [encoders, decoders, beamformer] or None to initialize new networks
        num_ue: number of UEs
        sens_beam: 1 if an additional constant-modulus sensing signal x_s is transmitted
        N_valid: number of samples (N_valid * N_block) of the fixed validation labels
        beta_c: magnitude |h_target| of the target path in the channel of UE1
        D_processing: None (power detector) or "sw" (sample weighting) at the sensing receiver
        sw_streams: transmit streams (0..num_ue-1: UEs, num_ue: x_s) considered by sample weighting, i.e. the
            streams that can illuminate a target in the sensing area (default None: all streams)
    """
    def __init__(self, M=16, SNR_s=[1, 1], SNR_c=[100, 200], train_params=[50, 100, 0.01, 1, 1], max_target=1, NNs=None,
                 num_ue=2, sens_beam=0, N_valid=10000, beta_c=0, D_processing=None, sw_streams=None):
        self.M = M
        self.SNR_s = SNR_s
        self.SNR_c = SNR_c
        self.train_params = train_params
        self.max_target = max_target
        self.num_ue = num_ue
        self.sens_beam = sens_beam
        self.beta_c = beta_c
        self.detect_processing = D_processing
        self.sw_streams = sw_streams

        k_a = [16, 1]  # antenna array

        self.enc = [QAM_encoder(M).to(device) for i in range(num_ue)]
        if NNs is None:
            self.dec = [Decoder(M).to(device) for i in range(num_ue)]
            self.beam = Beamformer(kx=k_a[0], ky=k_a[1], n_ue=num_ue+self.sens_beam).to(device)
        else:
            self.dec = NNs[1]
            self.beam = NNs[2]

        # Fixed validation labels (used for train=False)
        self.N_valid = N_valid
        batch_labels = torch.zeros((self.N_valid*int(self.train_params[4])*self.num_ue), dtype=torch.long, device=device)
        batch_labels.random_(int(self.M)).to(device)
        self.valid_labels = batch_labels.reshape(-1, self.num_ue)

    def run_system(self, train=True, cpr=None, SNR_s=None, SNR_c=None):
        """Simulate one batch.

        Args:
            train: True: training batch with new random labels and N_block drawn from
                   train_params[3:5]; False: validation with the fixed validation labels
            cpr: [min, max] of N_block for validation
            SNR_s, SNR_c: [min, max] SNRs for validation (linear)
        Returns:
            decoded: list of decoder logits per UE
            batch_cw: list of transmitted bits per UE
            t_NN: soft detection statistic (train) or hard decision (validation)
            target: target presence per observation (N_valid x 1)
            phi_valid: target angles per observation (N_valid x 2 x max_target)
            modulated: transmit signal at the antennas (N_valid*N_block x K)
            bm_detect: [Pd, Pf] of the detector (validation only)
        """
        if train:
            N_valid = 40000  # observations per training batch
            cpr_min = int(self.train_params[3])
            cpr_max = int(self.train_params[4])
            for i in range(self.num_ue):
                self.dec[i].train()
            self.beam.train()
            sigma_nc_all = 1/torch.sqrt(self.SNR_c if SNR_c is None else SNR_c).to(device)
            sigma_ns_all = 1/torch.sqrt(self.SNR_s if SNR_s is None else SNR_s).to(device)
        else:
            N_valid = self.N_valid
            self.beam.eval()
            cpr_min = cpr[0]
            cpr_max = cpr[1]
            sigma_nc_all = 1/torch.sqrt(SNR_c).to(device)
            sigma_ns_all = 1/torch.sqrt(SNR_s).to(device)

        #### random parameters
        # number of snapshots N_block of each observation
        cpr = torch.randint(cpr_min, cpr_max+1, (N_valid, 1), device=device)
        # noise standard deviations (uniformly distributed between the given SNR limits)
        sigma_nc = torch.rand((int(N_valid*cpr_max), self.num_ue)).to(device)*(sigma_nc_all[1]-sigma_nc_all[0])+sigma_nc_all[0]
        sigma_ns = (torch.rand(int(N_valid), 1).to(device)*(sigma_ns_all[1]-sigma_ns_all[0])+sigma_ns_all[0])
        sigma_ns_ex = sigma_ns.repeat(1, cpr_max).reshape(int(N_valid)*cpr_max)

        ### communication symbols
        if train:
            batch_labels = torch.zeros((N_valid*cpr_max*self.num_ue), dtype=torch.long, device=device)
            batch_labels.random_(int(self.M)).to(device)
            batch_labels = batch_labels.reshape(-1, self.num_ue)
        else:
            batch_labels = self.valid_labels

        batch_cw = [self.enc[i].coding()[batch_labels[:, i]] for i in range(self.num_ue)]  # transmitted bits

        # AoDs of the UEs: 50 deg and 70 deg
        theta_valid = torch.zeros((int(N_valid), 2, self.num_ue), device=device)
        theta_valid[:, 0, :] = np.pi/180*torch.tensor([50, 70]).to(device)
        theta_valid[:, 1, :] = np.pi/2
        theta_valid = torch.repeat_interleave(theta_valid, cpr_max, dim=0)

        ### sensing target: present with probability 1/2, angle uniform in [-20 deg, 20 deg]
        target_labels = torch.randint(self.max_target+1, (int(N_valid),)).to(device)
        target = torch.zeros((int(N_valid), self.max_target)).to(device)
        label_tensor = torch.zeros(self.max_target+1, self.max_target).to(device)
        for x in range(self.max_target+1):
            label_tensor[x] = torch.concat((torch.ones(x), torch.zeros(self.max_target-x)))
        target += label_tensor[target_labels]

        phi_valid = torch.zeros((int(N_valid), 2, self.max_target)).to(device)
        phi_valid[:, 0, :] = np.pi/180*(torch.rand((int(N_valid), self.max_target))*40-20)
        phi_valid[:, 1, :] = np.pi/2
        phi_valid[:, 0, :] *= target
        phi_valid[:, 1, :] *= target

        # the target is static during one observation of N_block snapshots
        phi_valid_ex = phi_valid.repeat(1, cpr_max, 1).reshape(cpr_max*N_valid, 2, self.max_target)

        ### precoding, Eq. (1)
        input_beam = torch.zeros((int(N_valid*cpr_max), 4)).to(device)
        input_beam[:, 0:2] = np.pi/180*torch.tensor([[-20.0, 20.0]]).repeat(int(N_valid*cpr_max), 1).to(device)
        input_beam[:, 2:4] = theta_valid[:, 0, 0:2]
        direction = self.beam(input_beam).to(device)  # precoding matrix V

        encoded = torch.zeros((N_valid*cpr_max, self.num_ue+self.sens_beam, 1)).type(torch.complex64)
        for i in range(self.num_ue):
            encoded[:, i] = torch.unsqueeze(self.enc[i](batch_labels[:, i]), 1).to(device)
        if self.sens_beam == 1:
            # constant-modulus sensing signal x_s with uniformly distributed phase
            encoded[:, i+1] = (1*torch.exp(1j*torch.rand(batch_labels[:, i].shape[0])*2*np.pi)).reshape(-1, 1)

        modulated = torch.squeeze(direction @ encoded).to(device)  # y = V x

        target_ex = target.repeat(1, 1, cpr_max).reshape(cpr_max*N_valid, self.max_target)

        ### communication channels
        decoded = []
        to_receiver = torch.squeeze(modulated.unsqueeze(2).transpose(1, 2) @ radiate(self.beam.kx, theta_valid[:, 0].reshape(-1), self.beam.ky, theta_valid[:, 1].reshape(-1)).reshape(-1, self.num_ue, self.beam.kx).transpose(1, 2))
        for i in range(self.num_ue):
            if i == 0:
                # UE1: the sensing target is an additional reflector if it is located in [10 deg, 20 deg]
                interferes = (phi_valid_ex[:, 0, i]*torch.squeeze(target_ex) > 10*np.pi/180)
                tr_2 = torch.sum(modulated * radiate(self.beam.kx, phi_valid_ex[:, 0, i], self.beam.ky, phi_valid_ex[:, 1, i]), axis=1)*interferes
                r1, beta = two_path_channel(torch.stack((to_receiver[:, i], tr_2)).mT, torch.tensor([1, self.beta_c]), sigma_nc[:, i])
                # CSI of x_1 via the direct path and via the target path
                CSI1 = beta[0] * torch.sum(direction[0, :, i] * radiate(self.beam.kx, theta_valid[:, 0, i], self.beam.ky, theta_valid[:, 1, i]), axis=1)
                CSI2 = beta[1] * torch.sum(direction[0, :, i] * radiate(self.beam.kx, phi_valid_ex[:, 0, i], self.beam.ky, phi_valid_ex[:, 1, i]), axis=1)*interferes
                CSI = CSI1+CSI2
                received = r1
            else:
                received, beta1 = rayleigh_channel(to_receiver[:, i], 1, sigma_nc[:, i])
                CSI = beta1 * torch.sum(direction[0, :, i] * radiate(self.beam.kx, theta_valid[:, 0, i], self.beam.ky, theta_valid[:, 1, i]), axis=1)
            decoded.append(self.dec[i](received, CSI, noise=sigma_nc[:, i]))

        ### sensing channel and detection
        received_rad, _ = radar_channel_swerling1(modulated, 1, sigma_ns_ex, (self.beam.kx, self.beam.ky), phi_valid=phi_valid_ex, target=target_ex)
        x_i = apply_cpr_mask(received_rad, cpr, cpr_max, N_valid, self.beam.kx*self.beam.ky)

        if self.detect_processing is None:
            t_NN = CFAR_detect_train(x_i, N_valid, sigma_ns, 0.01, cpr)
        elif self.detect_processing == "sw":
            # The sensing receiver knows the transmit streams x_u but not the AoA of the target, i.e. not which stream
            # illuminates it (e.g. S_QAM+CM: x_1 in [10 deg, 20 deg], x_s elsewhere). One sample-weighting statistic
            # D_SW,u is computed per candidate stream u (self.sw_streams, default: all streams) with weights from
            # |x_u,l|^2 and normalized by its heuristic threshold (chi-squared threshold scaled by the mean weight,
            # Sec. IV-A2); the decision statistic is the maximum over the candidate streams.
            streams = self.sw_streams if self.sw_streams is not None else range(self.num_ue + self.sens_beam)
            amplitudes = [torch.abs(encoded[:, u, 0]).reshape(-1, cpr_max) for u in streams]
            K_rx = int(self.beam.kx*self.beam.ky)

            def max_sw_statistic(x):
                ratios = []
                for amp in amplitudes:
                    margin, stat = CFAR_detect_train_sw(x, N_valid, sigma_ns, 0.01, cpr, amp, K=K_rx)
                    ratios.append(stat/(stat-margin))  # D_SW,u / threshold_u
                return torch.max(torch.stack(ratios), dim=0).values

            # The maximum of correlated statistics has no closed-form threshold. It is calibrated for Pf = 0.01 by
            # simulating noise-only observations with the same (known) transmit sequences and noise levels.
            noise_only = sigma_ns_ex.reshape(-1, 1)/np.sqrt(2)*(torch.randn(N_valid*cpr_max, K_rx) + 1j*torch.randn(N_valid*cpr_max, K_rx))
            noise_only = apply_cpr_mask(noise_only, cpr, cpr_max, N_valid, K_rx)
            with torch.no_grad():
                threshold = torch.quantile(max_sw_statistic(noise_only), 1-0.01)
            t_NN = max_sw_statistic(x_i) - threshold

        bm_detect = torch.zeros(2)
        if not train:
            t_NN = (t_NN > 0)  # hard decisions
            bm_detect[0] = torch.sum(torch.squeeze(t_NN)*torch.squeeze(target))/torch.sum(torch.squeeze(target)).to(device)
            bm_detect[1] = torch.sum(torch.squeeze(t_NN)*torch.squeeze(1-target))/torch.sum(torch.squeeze(1-target)).to(device)

        return decoded, batch_cw, t_NN, target, phi_valid, modulated, bm_detect
