import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from tqdm import tqdm, tqdm_notebook
import random
from time import time as tictoc
from scipy.optimize import fmin
from scipy.optimize import minimize
from scipy.optimize import brentq
from scipy.interpolate import RegularGridInterpolator

from IPython.core.display import display, HTML
from IPython.display import display, clear_output
display(HTML("<style>.container { width:100% !important; }</style>"))
np.set_printoptions(edgeitems=3, linewidth=200) 

plt.rcdefaults()  # start from a clean slate

plt.rcParams.update({
    #'text.usetex': True,
    'font.family': 'serif',

    # --- Larger text sizes (one notch above previous) ---
    'font.size': 14,            # base text
    'axes.labelsize': 16,       # x/y axis labels
    'axes.titlesize': 18,       # title
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,

    # --- Lines & ticks scaled accordingly ---
    'lines.linewidth': 1.8,
    'lines.markersize': 5.5,
    'axes.linewidth': 1.2,
    'xtick.major.size': 6,
    'xtick.major.width': 1.2,
    'xtick.minor.size': 4,
    'xtick.minor.width': 1.0,
    'ytick.major.size': 6,
    'ytick.major.width': 1.2,
    'ytick.minor.size': 4,
    'ytick.minor.width': 1.0,

    # --- Figure quality ---
    'figure.dpi': 300,
    'figure.constrained_layout.use': True,
})
