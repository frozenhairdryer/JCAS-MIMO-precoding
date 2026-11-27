"""Neural networks of the JCAS autoencoder: communication receiver (demapper) and precoder."""
from imports import *


class Decoder(nn.Module):
    """Communication receiver of one UE: MMSE equalization followed by an NN demapper.

    Input features: equalized sample (Re, Im), channel state information (Re, Im) and
    the noise variance. Output: log2(M) logits (LLRs) of the transmitted bits.
    """
    def __init__(self, M):
        super(Decoder, self).__init__()
        self.M = torch.as_tensor(M, device=device)
        self.fcR1 = nn.Linear(5, 10*self.M, device=device)
        self.fcR2 = nn.Linear(10*self.M, 10*self.M, device=device)
        self.fcR3 = nn.Linear(10*self.M, 10*self.M, device=device)
        self.fcR4 = nn.Linear(10*self.M, 10*self.M, device=device)
        self.fcR5 = nn.Linear(10*self.M, int(torch.log2(self.M)), device=device)
        self.activation_function = nn.ELU()

    def forward(self, x, CSI, noise):
        # MMSE equalizer
        mmse = torch.conj(CSI)/(torch.conj(CSI)*CSI+torch.squeeze(noise**2)).to(device)
        x_prep = x*mmse
        x_real = torch.cat((torch.view_as_real(x_prep).float(), torch.view_as_real(CSI), (noise**2).reshape(-1, 1)), 1)
        out = self.activation_function(self.fcR1(x_real))
        out = self.activation_function(self.fcR2(out))
        out = self.activation_function(self.fcR3(out))
        out = self.activation_function(self.fcR4(out))
        logits = self.fcR5(out)
        return logits


class Beamformer(nn.Module):
    """Precoder: outputs the precoding matrix V (K x n_ue) for the transmit streams.

    Input (4 values): [theta_min, theta_max] of the sensing area and the AoDs of the two UEs.
    The streams are the UE signals x_1..x_NUE and, optionally, the sensing signal x_s
    (n_ue counts all streams). V is normalized to unit total transmit power.
    """
    def __init__(self, kx, ky=1, n_ue=1):
        super(Beamformer, self).__init__()
        self.kx = torch.as_tensor(kx)  # number of antennas in x-direction
        self.ky = torch.as_tensor(ky)  # number of antennas in y-direction
        self.n_ue = n_ue               # number of transmit streams (columns of V)

        self.fcB1 = nn.Linear(4, self.kx, device=device)
        # fcB2 is not used in forward(); it is kept so that the published trained models can be loaded
        self.fcB2 = nn.Linear(self.kx, self.kx, device=device)
        self.fcB3 = nn.Linear(self.kx, self.kx*2, device=device)
        self.fcB4 = nn.Linear(self.kx*2, self.kx*2*n_ue, device=device)

        if ky > 1:
            self.fcA1 = nn.Linear(4, self.ky, device=device)
            self.fcA2 = nn.Linear(self.ky, self.ky, device=device)
            self.fcA3 = nn.Linear(self.ky, self.ky*2, device=device)
            self.fcA4 = nn.Linear(self.ky*2, self.ky*2*n_ue, device=device)
        self.activation_function = nn.ELU()

    def forward(self, Theta):
        out = self.activation_function(self.fcB1(Theta)).to(device)
        out_2 = self.activation_function(self.fcB3(out)).to(device)
        outx = torch.view_as_complex(torch.reshape(self.activation_function(self.fcB4(out_2)), (-1, self.kx, self.n_ue, 2))).to(device)

        if self.ky > 1:
            out = self.activation_function(self.fcA1(Theta)).to(device)
            out = self.activation_function(self.fcA2(out)).to(device)
            out_2 = self.activation_function(self.fcA3(out)).to(device)
            outy = torch.view_as_complex(torch.reshape(self.activation_function(self.fcA4(out_2)), (-1, self.ky, self.n_ue, 2))).to(device)
            out_allp = outx @ outy
        else:
            out_allp = outx

        # normalize to unit total transmit power
        d = torch.sum(torch.sum(torch.abs(out_allp)**2, dim=1), dim=1).to(device)
        out_all = torch.reshape(out_allp, (-1, self.kx*self.ky, self.n_ue))/torch.reshape(torch.sqrt(d), (-1, 1, 1))
        return out_all


def comm_loss_ra(rx, tx_bits, alpha):
    """Communication loss L_comm of Eq. (46): negative alpha-fair utility of the per-UE rates.

    The rate of UE u is approximated by R_u = log2(M) - sum_i BCE(b_iu, b_hat_iu).
    alpha = 1: proportional fairness, L = -sum_u log2(R_u),
    otherwise: L = -sum_u R_u^(1-alpha)/(1-alpha).

    Args:
        rx (list of N x log2(M)): decoder logits of each UE
        tx_bits (list of N x log2(M)): transmitted bits of each UE
    """
    loss = nn.BCEWithLogitsLoss(reduction='none')
    logM = (rx[0].shape[1])

    l = 0
    if alpha == 1:
        for i in range(len(rx)):
            if (torch.mean(torch.sum(loss(rx[i], tx_bits[i])/np.log(2), dim=1), dim=0))<logM:
                l += -torch.log2(logM-torch.mean(torch.sum(loss(rx[i], tx_bits[i])/np.log(2), dim=1), dim=0))
            else:
                l += 20 + torch.mean(torch.sum(loss(rx[i], tx_bits[i])/np.log(2), dim=1), dim=0)
    else:
        for i in range(len(rx)):
            if torch.sum(torch.mean(loss(rx[i], tx_bits[i])/np.log(2), dim=0))<logM:
                l += -torch.pow(logM-torch.sum(torch.mean(loss(rx[i], tx_bits[i])/np.log(2), dim=0), dim=0), 1-alpha)/(1-alpha)
            else:
                l += 20 + torch.mean(torch.sum(loss(rx[i], tx_bits[i])/np.log(2), dim=1), dim=0)
            
    return l


def save_models(path, dec, beam, M, case="", htarget_train=None):
    """Save the trainable networks (decoders and precoder) in the format read by load_models."""
    ck = {'case': case, 'htarget_train': htarget_train, 'M': int(M), 'num_ue': len(dec),
          'kx': int(beam.kx), 'ky': int(beam.ky), 'n_streams': int(beam.n_ue),
          'decoder': [{k: v.cpu() for k, v in d.state_dict().items()} for d in dec],
          'beamformer': {k: v.cpu() for k, v in beam.state_dict().items()}}
    torch.save(ck, path)


def load_models(path, num_ue=2):
    """Load a trained model (see models/) and return [encoders, decoders, beamformer, None]
    as expected by system_runner, together with the number of streams of the precoder."""
    from functions import QAM_encoder
    ck = torch.load(path, map_location=device)
    M = torch.tensor([ck['M']], device=device)
    enc = [QAM_encoder(M).to(device) for _ in range(ck['num_ue'])]
    dec = []
    for sd in ck['decoder']:
        d = Decoder(M).to(device)
        d.load_state_dict(sd)
        dec.append(d)
    beam = Beamformer(kx=ck['kx'], ky=ck['ky'], n_ue=ck['n_streams']).to(device)
    beam.load_state_dict(ck['beamformer'])
    return [enc, dec, beam, None], ck['n_streams']-ck['num_ue']
