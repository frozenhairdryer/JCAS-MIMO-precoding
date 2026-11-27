"""Common imports and global setup shared by all modules.

On import, a time-stamped output folder ``figures/<timestamp>`` is created
(or the folder given by the environment variable ``JCAS_OUTDIR``).
All figures, text files with plot data, and the log file of a run are written there.
"""
import os
import io
import logging
import datetime
from logging import raiseExceptions

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
import matplotlib.pyplot as plt
import pickle

# Output folder (figures/<timestamp>, or the folder given by the environment variable JCAS_OUTDIR) and logging
namespace = str(datetime.datetime.now())
figdir = os.environ.get("JCAS_OUTDIR") or os.path.join("figures", namespace)
os.makedirs(figdir, exist_ok=True)
logging.basicConfig(filename=os.path.join(figdir, "log" + namespace + ".txt"), level=logging.DEBUG, filemode='w')
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('PIL').setLevel(logging.WARNING)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
logging.info("Device is " + str(device))
