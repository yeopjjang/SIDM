from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd

output = Path(__file__).resolve().parent
source = output.parent / 'nominal_signal_model_crosscheck.csv'
output.mkdir(exist_ok=True)
data = pd.read_csv(source, float_precision='round_trip')
data = data.loc[data.signal_decay.eq('4Mu')].copy()
assert len(data) == data['sample'].nunique() == 60
assert (data[['S_A', 'S_C']] > 0).all().all()
assert data.a_phi.eq(2.).all() and data.a_iso.eq(.3).all()
data['A_over_C'] = data.S_A / data.S_C
masses = (200., 500., 800., 1000.)
dark_masses = (.25, 1.2, 5.)
lifetimes = (.3, 3., 30., 150., 300.)
colors = { .25: '#0072B2', 1.2: '#D55E00', 5.: '#009E73' }
style = {
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.labelsize': 12, 'axes.titlesize': 15,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'axes.edgecolor': '#606975', 'axes.linewidth': .8,
    'text.color': '#1B2636', 'axes.labelcolor': '#1B2636',
    'xtick.color': '#455366', 'ytick.color': '#455366',
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'axes.spines.top': False,
    'axes.spines.right': False,
}
with plt.rc_context(style):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.98, bottom=.115, top=.795,
                        wspace=.13, hspace=.24)
    fig.text(.085, .955, 'Signal yields in regions A and C', fontsize=22, weight='bold', ha='left')
    fig.text(.085, .918, r'Reconstructed $4\mu$ · all 60 matching signal hypotheses', fontsize=12.5,
             color='#455366', ha='left')
    fig.text(.085, .884,
             r'Nominal DD · $m_{\mathrm{LJ\,LJ}}\geq150$ GeV · $I_0<0.3$ · common $|\Delta\phi|$ boundary $=2.0$ rad',
             fontsize=10.5, color='#455366', ha='left')
    handles = [Line2D([], [], color=colors[m], lw=2,
                      label=rf'$m_{{Z_D}}={m:g}$ GeV') for m in dark_masses]
    handles += [Line2D([], [], color='#303B49', marker='o', ms=5.5, lw=1.8,
                       label='Region A', mfc='#303B49'),
                Line2D([], [], color='#303B49', marker='o', ms=5.5, lw=1.6,
                       label='Region C', ls=(0, (4, 2.5)), mfc='white', mew=1.3)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.075, .857),
               ncol=5, frameon=False, handlelength=2.2, columnspacing=1.7,
               fontsize=10.5)
    coverage = []
    for ax, mass in zip(axes.flat, masses):
        own = data.loc[data.m_B_GeV.eq(mass)]
        assert len(own) == 15
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(.23, 390.)
        ax.set_ylim(1e-5, 3e2)
        ax.grid(axis='y', which='major', color='#DDE3EB', linewidth=.7)
        ax.grid(axis='x', which='major', color='#EDF0F4', linewidth=.6)
        ax.set_axisbelow(True)
        for dark in dark_masses:
            part = own.loc[own.m_ZD_GeV.eq(dark)].sort_values('lab_Lxy_cm')
            np.testing.assert_allclose(part.lab_Lxy_cm.to_numpy(), lifetimes)
            for region, fill, line in (('A', colors[dark], '-'), ('C', 'white', (0, (4, 2.5)))):
                value = part['S_' + region].to_numpy()
                error = np.sqrt(part['var_S_' + region].to_numpy())
                ax.errorbar(part.lab_Lxy_cm, value, yerr=error,
                            color=colors[dark], fmt='o', linestyle=line,
                            linewidth=1.8, ms=5.6, markerfacecolor=fill,
                            markeredgecolor=colors[dark], markeredgewidth=1.2,
                            ecolor=colors[dark], elinewidth=.8, capsize=2.0,
                            zorder=3 if region == 'A' else 2)
        minimum_point = own.loc[own.A_over_C.idxmin()]
        maximum_point = own.loc[own.A_over_C.idxmax()]
        minimum = minimum_point.A_over_C
        maximum = maximum_point.A_over_C
        ax.set_title(rf'$m_B={mass:g}$ GeV', loc='left', pad=10, weight='medium')
        ax.text(.98, .035, rf'Max. central $S_A/S_C$: {maximum:.1f}' + '\n'
                + rf'$S_A={maximum_point.S_A:.5g}$, $S_C={maximum_point.S_C:.5g}$ events' + '\n'
                + rf'Min. central $S_A/S_C$: {minimum:.1f}' + '\n'
                + rf'$S_A={minimum_point.S_A:.5g}$, $S_C={minimum_point.S_C:.5g}$ events',
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=9.5, color='#566275',
                bbox=dict(facecolor='white', edgecolor='none', alpha=.92, pad=2))
        ax.xaxis.set_major_locator(FixedLocator(lifetimes))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10., numticks=9))
        coverage.append(dict(m_B_GeV=mass, hypotheses=len(own), min_A_over_C=float(minimum),
                             min_ratio_sample=minimum_point['sample'],
                             S_A_at_min_ratio=float(minimum_point.S_A),
                             S_C_at_min_ratio=float(minimum_point.S_C),
                             max_A_over_C=float(maximum),
                             max_ratio_sample=maximum_point['sample'],
                             S_A_at_max_ratio=float(maximum_point.S_A),
                             S_C_at_max_ratio=float(maximum_point.S_C)))
    fig.supxlabel(r'Mean lab $L_{xy}$ [cm]', x=.535, y=.052, fontsize=12)
    fig.supylabel('Expected signal events', x=.018, y=.46, fontsize=12)
    fig.text(.085, .018, r'15 hypotheses per panel: 3 dark-photon masses $\times$ 5 lifetimes. '
             r'Error bars: $\sqrt{\sum w^2}$. Lines guide the eye.', fontsize=9.1, color='#667386')
    path = output/'signal_A_C_by_bound_mass.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)

data.to_csv(output/'signal_A_C_by_bound_mass.csv', index=False)
(output/'design_summary.json').write_text(json.dumps(dict(
    source=f'../{source.name}', signal_decay='4Mu', models=60, coverage=coverage,
    figure=path.name, nominal_spec=dict(a_iso=.3, b_iso=.3, a_phi=2., c_phi=2.),
    x_axis='Mean lab Lxy [cm]', y_axis='Expected signal events',
    region_A='solid line, filled circle', region_C='dashed line, open circle',
    error_bars='sqrt(sumw2)', highlighted_benchmarks=[]), indent=2)+'\n')
print(path)
print(coverage)
