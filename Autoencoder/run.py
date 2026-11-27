"""Train the MU-MIMO JCAS autoencoder (Sec. VI-A, Fig. 10).

Usage (from the repository root):
    python Autoencoder/run.py <htarget> [--variant S_CM|S_QAM_CM|S_QAM] [--phase all|pretrain|finetune]
                              [--init <model.pt>] [--out <model.pt>] [--pretrain_epochs N]
                              [--processing sw] [--seed N]

    htarget     magnitude |h_target| of the interference of the sensing target at UE1 (ignored for S_CM)
    --variant   S_QAM_CM (default): sensing signal x_s and communication signals
                S_CM:  sensing signal x_s, always trained with htarget = 0 (Sec. VI-C)
                S_QAM: no sensing signal x_s (2-stream precoder)
    --phase     pretrain: stage 1 only (communication loss and illumination of the sensing area, Eq. (47));
                          the model of the last epoch is kept
                finetune: stages with the detection loss, Eq. (46); start from --init;
                          the model of the best epoch of every stage is kept
                all:      pretrain + finetune
    --init      model to start from (e.g. the output of --phase pretrain)
    --out       output file; default: figures/<timestamp>/<variant>_<htarget>.pt
    --pretrain_epochs  number of pre-training epochs (default 200)

S_CM and S_QAM_CM use a 3-stream precoder, S_QAM a 2-stream precoder. S_CM is pre-trained with htarget = 0.

The models in models/ were trained in two steps, --phase pretrain and --phase finetune --init <pre-trained model>,
both with --seed 1 (see README.md):
    S_CM.pt      --variant S_CM (htarget = 0)
    S_QAM_CM.pt  htarget = 0.1, --variant S_QAM_CM
    S_QAM.pt     htarget = 0.1, --variant S_QAM
"""
import argparse
import datetime
import os

from training_routine import *

parser = argparse.ArgumentParser(description="Train the MU-MIMO JCAS autoencoder")
parser.add_argument("htarget", type=float, help="magnitude of the target interference |h_target| at UE1")
parser.add_argument("--num_ue", type=int, default=2, help="number of UEs")
parser.add_argument("--variant", choices=["S_CM", "S_QAM_CM", "S_QAM"], default="S_QAM_CM")
parser.add_argument("--no-sensing-signal", action="store_true", help="same as --variant S_QAM")
parser.add_argument("--phase", choices=["all", "pretrain", "finetune"], default="all")
parser.add_argument("--init", default=None, help="model to start training from")
parser.add_argument("--out", default=None, help="output file of the trained model")
parser.add_argument("--processing", choices=["sw"], default=None, help="receive processing at the sensing receiver (default: power detector)")
parser.add_argument("--seed", type=int, default=None, help="random seed")
parser.add_argument("--pretrain_epochs", type=int, default=200, help="number of epochs of the pre-training (30 batches each)")
args = parser.parse_args()

if args.no_sensing_signal:
    args.variant = "S_QAM"
if args.variant == "S_CM" and args.htarget != 0:
    # S_CM is defined by training without target interference (Sec. VI-C)
    print("S_CM is always trained with htarget = 0 (requested: %g)" % args.htarget)
    args.htarget = 0.0
if args.phase == "finetune" and args.init is None:
    parser.error("--phase finetune requires --init")
if args.seed is not None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

begin_time = datetime.datetime.now()

M = torch.tensor([16], dtype=int).to(device)  # 16-QAM
wr = 0.2                                       # weight w_s of the detection loss, Eq. (46)
beta = args.htarget
num_ue = args.num_ue
sens_beam = 0 if args.variant == "S_QAM" else 1
processing = args.processing
out = args.out or os.path.join(figdir, "%s_%s.pt" % (args.variant, str(round(beta, 3))))

# SNR ranges during training (a value is drawn uniformly for every sample)
SNR_s = torch.pow(10.0, torch.tensor([-10, 0], device=device)/10)
SNR_c = torch.pow(10.0, torch.tensor([7, 15], device=device)/10)

logging.info("MIMO JCAS training with %d UEs, 1 target, %s" % (num_ue, str(vars(args))))
logging.info("Modulation Symbols: "+str(M))
logging.info("SNR sensing = "+str(SNR_s))
logging.info("SNR Communication = "+str(SNR_c))

NNs = None
if args.init is not None:
    NNs, init_sens = load_models(args.init, num_ue)
    if init_sens != sens_beam:
        raise ValueError("%s has %d sensing stream(s), variant %s needs %d" % (args.init, init_sens, args.variant, sens_beam))
    NNs = NNs[:3]
    logging.info("Start from model " + args.init)

common = dict(weight_sens=wr, max_target=1, plotting=True, namespace=namespace, num_ue=num_ue,
              beta_corr=beta, detect_processing=processing, sens_beam=sens_beam)
# train_params = [epochs, batches per epoch, learning rate, N_block min, N_block max]
if args.phase in ("all", "pretrain"):
    # pre-training: communication + illumination of the sensing area (Eq. (47)); keeps the last epoch, since the
    # best-epoch metric (SER - Pd + Pf) does not contain the illumination term
    enc, dec, beam, *_ = train_network(M, SNR_s, SNR_c, train_params=[args.pretrain_epochs, 30, 0.001, 1, 5], stage=1, NNs=NNs,
                                       select_best=False, **common)
    NNs = [enc, dec, beam]
if args.phase in ("all", "finetune"):
    # add detection loss, keep a small illumination term
    enc, dec, beam, *_ = train_network(M, SNR_s, SNR_c, train_params=[50, 30, 0.001, 1, 5], stage=3, NNs=NNs, **common)
    # loss of Eq. (46) with increasing observation length
    enc, dec, beam, *_ = train_network(M, SNR_s, SNR_c, train_params=[50, 50, 0.001, 1, 5], stage=None, NNs=[enc, dec, beam], **common)
    enc, dec, beam, *_ = train_network(M, SNR_s, SNR_c, train_params=[50, 50, 0.001, 1, 15], stage=None, NNs=[enc, dec, beam], **common)

os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
case = args.variant if args.phase != "pretrain" else "pretrain_" + ("x_s" if sens_beam else "no_x_s")
save_models(out, dec, beam, M, case=case, htarget_train=beta)
logging.info("Model saved to " + out)
logging.info("Training run finished after %s" % str(datetime.datetime.now()-begin_time))
