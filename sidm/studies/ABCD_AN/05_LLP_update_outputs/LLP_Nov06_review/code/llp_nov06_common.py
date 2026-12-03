"""Shared presentation settings for the November 6 LLP slide review.

These helpers consume the frozen 05 report tables; they do not open event files.
"""
from pathlib import Path

import mplhep as hep
import pandas as pd


COLORS = {
    'QCD': '#8B2BB8', 'DY': '#B5AB70',
    'TTJets': '#3D91D4', 'Diboson': '#777B87',
    'background': '#2878AE', 'signal': '#B32424',
    'prediction': '#B32424', 'observed': '#222222',
}
STYLE = {
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
    'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 12,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9,
    'axes.linewidth': .8, 'figure.dpi': 110, 'savefig.dpi': 150,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    'mathtext.fontset': 'dejavusans',
}
ISO_LABEL = r'$\mathrm{LJ}_{\mu}$ Isolation ($I_{\mu}$)'
LEADING_ISO_LABEL = r'Leading $\mathrm{LJ}_{\mu}$ Isolation ($I_{\mu}$)'
ANGLE_LABEL = r'$|\Delta\phi_{\mathrm{LJ,LJ}}|$ [rad]'
MASS_LABEL = r'$M_{\mathrm{LJ,LJ}}$'


def load_table(root, name):
    """Read one frozen report table without invoking its report builder."""
    return pd.read_csv(Path(root) / '05_LLP_update_outputs' / 'tables' /
                       (name.removesuffix('.csv') + '.csv'),
                       float_precision='round_trip')


def cms_label(ax, data=False):
    """Use the CMS label at each quantitative panel, at a modest font size."""
    return hep.cms.text('Work in progress' if data else 'Simulation',
                        ax=ax, loc=0, fontsize=10)


def style_axis(ax):
    """Keep common axes typography without imposing a numerical range."""
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='0.9', linewidth=.6)
    ax.tick_params(direction='in', top=True, right=True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('0.3')
        spine.set_linewidth(.8)


def bool_column(frame, name, default=True):
    """Read explicit CSV booleans; a missing status is never inferred from NaN."""
    if name not in frame:
        return pd.Series(default, index=frame.index)
    return frame[name].astype(str).str.lower().isin(('true', '1'))
