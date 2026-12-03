"""MC-only companion-selection projections for the November 6 review plots."""
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import mplhep as hep
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from llp_nov06_common import (ANGLE_LABEL, COLORS, ISO_LABEL, LEADING_ISO_LABEL,
                              cms_label, load_table, style_axis)


PROCESSES = ('Diboson', 'TTJets', 'DY', 'QCD')
BACKGROUND_COLORS = {
    'Diboson': '#717581', 'TTJets': '#3f90da',
    'DY': '#b9ac70', 'QCD': '#832db6',
}
BACKGROUND_LABELS = {'Diboson': 'Diboson', 'TTJets': 'TT', 'DY': 'DY', 'QCD': 'QCD'}
BENCHMARKS = {
    'two_mu': '2Mu2E_800GeV_1p2GeV_1p2mm',
    'four_mu': '4Mu_800GeV_5p0GeV_5p0mm',
}


def _split(edges, threshold):
    matches = np.flatnonzero(np.isclose(edges, threshold, rtol=0, atol=1e-12))
    if len(matches) != 1:
        raise AssertionError('Requested boundary is not a unique native bin edge.')
    return int(matches[0]) + 1


def _sum_planes(planes, components=False):
    planes = list(planes)
    reference = planes[0]
    for plane in planes:
        for name in ('xedges', 'yedges'):
            np.testing.assert_array_equal(plane[name], reference[name])
    result = dict(values=sum(p['values'] for p in planes),
                  variances=sum(p['variances'] for p in planes),
                  xedges=reference['xedges'], yedges=reference['yedges'])
    if components:
        result['components'] = {}
        for component in PROCESSES:
            entries = [p['components'][component] for p in planes
                       if component in p.get('components', {})]
            result['components'][component] = {
                field: sum((entry[field] for entry in entries),
                           np.zeros_like(result[field]))
                for field in ('values', 'variances')}
    return result


def _load_planes(root):
    with (root/'02_2MU2E_AN_extended_MJJ_outputs/cache/full_mc.pkl').open('rb') as handle:
        result = pickle.load(handle)['result']
    planes = {'two_mu': {
        'Background MC': result['backgrounds'][('DD', 'nominal')],
        'Signal': result['signals'][('DD', 'nominal')][BENCHMARKS['two_mu']]}}
    del result
    with (root/'03_4MU_AN_outputs/cache/native_4mu.pkl').open('rb') as handle:
        inputs = pickle.load(handle)['inputs']
    keys = [key for key in inputs['native_backgrounds']
            if key[0] == 'DD' and key[1] >= 150.]
    if not any(np.isinf(key[2]) for key in keys):
        raise AssertionError('Nominal DD must include the unbounded high-mass tail.')
    planes['four_mu'] = {
        'Background MC': _sum_planes((inputs['native_backgrounds'][key] for key in keys),
                                     components=True),
        'Signal': _sum_planes(inputs['native_signals'][key][BENCHMARKS['four_mu']]
                              for key in keys)}
    return planes


def _projection(plane, variable, angle):
    if variable == 'mu_iso':
        selection = (slice(None), slice(_split(plane['yedges'], angle), None))
        axis, edges = 1, plane['xedges']
    else:
        selection = (slice(_split(plane['xedges'], 0.),
                           _split(plane['xedges'], .3)), slice(None))
        axis, edges = 0, plane['yedges']
    return (plane['values'][selection].sum(axis=axis),
            plane['variances'][selection].sum(axis=axis), np.asarray(edges))


def _projection_table(channel, sample, component, variable, projection, angle):
    values, variances, edges = projection
    rows = []
    last_visible = _split(edges, 2.) if variable == 'mu_iso' else len(values)-1
    for index in range(1, last_visible):
        low, high = edges[index-1:index+1]
        width = high-low
        rows.append(dict(low=low, high=high, kind='visible', displayed=True,
                         native_bins=1, sumw=values[index], sumw2=variances[index],
                         density=values[index]/width,
                         density_variance=variances[index]/width**2))
    for low, high, indices, kind in (
            (-np.inf, edges[0], slice(0, 1), 'underflow'),
            (edges[last_visible-1], np.inf, slice(last_visible, None), 'overflow')):
        rows.append(dict(low=low, high=high, kind=kind, displayed=False,
                         native_bins=len(values[indices]),
                         sumw=values[indices].sum(), sumw2=variances[indices].sum(),
                         density=np.nan, density_variance=np.nan))
    frame = pd.DataFrame(rows)
    frame['error'] = np.sqrt(frame.sumw2)
    frame['density_error'] = np.sqrt(frame.density_variance)
    frame['channel'] = channel
    frame['sample'] = sample
    frame['component'] = component
    frame['variable'] = variable
    frame['mass_low'] = 150.
    frame['mass_high'] = np.inf
    frame['partner_iso_low'], frame['partner_iso_high'] = 0., .5
    frame['companion_cut'] = (f'abs_dphi >= {angle:g}' if variable == 'mu_iso'
                              else '0 <= leading isolation < 0.3' if channel == 'four_mu'
                              else '0 <= muon isolation < 0.3')
    frame['signal_normalization'] = 'Stored model cross section; no additional scaling'
    np.testing.assert_allclose([frame.sumw.sum(), frame.sumw2.sum()],
                               [values.sum(), variances.sum()], rtol=1e-12, atol=1e-12)
    shown = frame.loc[frame.displayed]
    widths = shown.high-shown.low
    np.testing.assert_allclose([np.sum(shown.density*widths),
                                np.sum(shown.density_variance*widths**2)],
                               [shown.sumw.sum(), shown.sumw2.sum()],
                               rtol=1e-12, atol=1e-12)
    return frame


def _validate_sources(root, channel, planes, projections, angle):
    baseline = load_table(root, channel+'_baseline_1d')
    if 'case' in baseline:
        baseline = baseline.loc[baseline['case'].eq('current')]
    case = 'fixed_A_angle_buffer' if channel == 'two_mu' else 'current'
    for name, plane in planes.items():
        sample = 'Background MC' if name == 'Background MC' else BENCHMARKS[channel]
        for axis, variable in ((0, 'mu_iso'), (1, 'abs_dphi')):
            part = baseline.loc[baseline['sample'].eq(sample) & baseline.variable.eq(variable)]
            np.testing.assert_allclose(part.value, plane['values'].sum(axis=1-axis),
                                       rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(part.variance, plane['variances'].sum(axis=1-axis),
                                       rtol=1e-12, atol=1e-12)
        iso, iso_var, _ = projections[name]['mu_iso']
        phi, phi_var, _ = projections[name]['abs_dphi']
        lo, hi = _split(plane['xedges'], 0.), _split(plane['xedges'], .3)
        start = _split(plane['yedges'], angle)
        moment = [iso[lo:hi].sum(), iso_var[lo:hi].sum()]
        np.testing.assert_allclose(moment, [phi[start:].sum(), phi_var[start:].sum()],
                                   rtol=1e-12, atol=1e-12)
        table = load_table(root, channel+('_cases_mc_regions' if name == 'Background MC'
                                          else '_cases_signal_regions'))
        selected = table.loc[table['case'].eq(case) & table.plane.eq('DD') & table.region.eq('A')]
        if name == 'Background MC':
            expected = selected[['background', 'var_background']].iloc[0]
        else:
            expected = selected.loc[selected['sample'].eq(sample), ['S', 'var_S']].iloc[0]
        np.testing.assert_allclose(moment, expected.to_numpy(float), rtol=1e-12, atol=1e-12)


def make_baseline(root):
    """Return native-bin event yields, the unchanged flow table and MC checks."""
    root = Path(root).resolve()
    planes = _load_planes(root)
    rows = []
    with plt.rc_context({**hep.style.CMS,
                         'font.size':11, 'axes.titlesize':12, 'axes.labelsize':13,
                         'xtick.labelsize':10, 'ytick.labelsize':10}):
        fig = plt.figure(figsize=(14., 8.3))
        positions = ((.550, .850), (.120, .420))
        for row, (channel, angle) in enumerate((('two_mu', 2.6), ('four_mu', 2.))):
            source = planes[channel]
            background = source['Background MC']
            components = background.get('components', {})
            if set(components)-set(PROCESSES):
                raise AssertionError('Unexpected process category in the background plane.')
            for field in ('values', 'variances'):
                np.testing.assert_allclose(sum((components.get(name, {}).get(field,
                    np.zeros_like(background[field])) for name in PROCESSES)),
                    background[field], rtol=1e-12, atol=1e-12)
            projected = {name: {variable: _projection(plane, variable, angle)
                                for variable in ('mu_iso', 'abs_dphi')}
                         for name, plane in source.items()}
            _validate_sources(root, channel, source, projected, angle)
            for col, variable in enumerate(('mu_iso', 'abs_dphi')):
                bottom, top = positions[row]
                ax = fig.add_axes([.080+col*.480, bottom, .415, top-bottom])
                tables = {}
                for name, plane in source.items():
                    tables[name] = _projection_table(channel,
                        'Background MC' if name == 'Background MC' else BENCHMARKS[channel],
                        name, variable, projected[name][variable], angle)
                for component in PROCESSES:
                    item = components.get(component, {})
                    plane = dict(values=item.get('values', np.zeros_like(background['values'])),
                                 variances=item.get('variances', np.zeros_like(background['variances'])),
                                 xedges=background['xedges'], yedges=background['yedges'])
                    tables[component] = _projection_table(channel, component, component,
                        variable, _projection(plane, variable, angle), angle)
                rows.extend(tables.values())
                bg = tables['Background MC'].loc[lambda frame: frame.displayed]
                signal = tables['Signal'].loc[lambda frame: frame.displayed]
                edges = np.r_[bg.low.to_numpy(), bg.high.iloc[-1]]
                centers = (bg.high.to_numpy()+bg.low.to_numpy())/2
                total = np.zeros(len(bg))
                for component in PROCESSES:
                    yields = tables[component].loc[lambda frame: frame.displayed, 'sumw'].to_numpy(float)
                    if np.any(yields < 0):
                        raise AssertionError('A logarithmic positive stack cannot hide negative MC bins.')
                    ax.stairs(total+yields, edges, baseline=total, fill=True,
                              color=BACKGROUND_COLORS[component], alpha=.6,
                              linewidth=1., zorder=1)
                    total += yields
                np.testing.assert_allclose(total, bg.sumw, rtol=1e-12, atol=1e-12)
                error = bg.error.to_numpy(float)
                valid = (total>0) | (error>0)
                lower = np.where(valid, np.maximum(total-error, 0.), np.nan)
                upper = np.where(valid, total+error, np.nan)
                ax.errorbar(centers[valid], total[valid], yerr=error[valid], fmt='none',
                            ecolor='black', elinewidth=1., capsize=0, zorder=3)
                ax.stairs(signal.sumw.to_numpy(float), edges,
                          color='red', lw=2.5, linestyle='-', zorder=4)
                signal_values = signal.sumw.to_numpy(float)
                signal_valid = signal_values > 0
                ax.errorbar(centers[signal_valid], signal_values[signal_valid],
                            yerr=signal.error.to_numpy(float)[signal_valid],
                            fmt='none', ecolor='red', elinewidth=1., capsize=0, zorder=4)
                positive = np.r_[total[total>0], signal_values[signal_values>0]]
                low_candidates = lower[lower>1e-12*max(float(upper[valid].max()), 1.)]
                ymin = min(positive.min(), low_candidates.min() if len(low_candidates) else positive.min())/3
                ymax = max(float(np.nanmax(upper)), float(signal.sumw.max()))*2
                ax.set_yscale('log')
                ax.set_ylim(ymin, ymax)
                if variable == 'mu_iso':
                    ax.axvline(.3, color='0.25', ls='--', lw=1.)
                    ax.set(xlim=(0., 2.), xlabel=ISO_LABEL if channel == 'two_mu' else LEADING_ISO_LABEL,
                           ylabel='Events')
                    ax.set_xticks([0., .3, .5, 1., 1.5, 2.])
                    ax.set_title(rf'$|\Delta\phi_{{\mathrm{{LJ,LJ}}}}|\geq{angle:g}$ rad', loc='right', fontsize=11)
                else:
                    for boundary in ((2.4, 2.6) if channel == 'two_mu' else (2.,)):
                        ax.axvline(boundary, color='0.25', ls=':' if boundary == 2.4 else '--', lw=1.)
                    ax.set(xlim=(0., np.pi), xlabel=ANGLE_LABEL,
                           ylabel='Events')
                    ticks = [0., 1., 2., 2.4, 2.6, np.pi] if channel == 'two_mu' else [0., 1., 2., np.pi]
                    ax.set_xticks(ticks, [r'$\pi$' if value == np.pi else f'{value:g}' for value in ticks])
                    cut = r'$0\leq I_\mu<0.3$' if channel == 'two_mu' else r'$0\leq\mathrm{Leading}\ I_\mu<0.3$'
                    ax.set_title(cut, loc='right', fontsize=11)
                style_axis(ax)
                ax.grid(False)
                cms_label(ax, data=False)
            model = (r'$2\mu2e$: $m_{\mathcal{B}}=800$ GeV, $m_{Z_d}=1.2$ GeV, $c\tau=1.2$ mm'
                     if channel == 'two_mu' else
                     r'$4\mu$: $m_{\mathcal{B}}=800$ GeV, $m_{Z_d}=5$ GeV, $c\tau=5$ mm')
            fig.text(.080, positions[row][1]+.052, model, fontsize=11, ha='left', va='center')
        handles = [Patch(facecolor=BACKGROUND_COLORS[name], alpha=.6,
                         label=BACKGROUND_LABELS[name]) for name in PROCESSES]
        handles += [Line2D([], [], color='black', marker='|', ls='', label='MC stat.'),
                    Line2D([], [], color='red', lw=2.5, label='Signal benchmark')]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .956),
                   frameon=False, ncol=6, fontsize=10, columnspacing=1.5)
        fig.suptitle(r'Nominal DD MC, $M_{\mathrm{LJ,LJ}}\geq150$ GeV', fontsize=15, y=.993)
        fig.text(.985, .976, r'$59.83\ \mathrm{fb}^{-1}$ (13 TeV)',
                 ha='right', fontsize=9, color='.3')
    transformed = pd.concat(rows, ignore_index=True)
    checks = dict(MC_only_cached_inputs=True, stored_model_cross_sections_reused=True,
                  background_components_sum_to_total=True,
                  original_baseline_projection_moments_reproduced=True,
                  companion_selection_A_moments_reproduced=True,
                  density_integrals_preserve_sumw_and_sumw2=True,
                  isolation_visible_underflow_and_overflow_partition_preserved=True,
                  native_boundaries_preserved_no_interpolation=True,
                  nominal_mass_has_no_upper_bound=True, no_DATA_queries=True,
                  no_source_or_cache_files_written=True,
                  one_reference_signal_per_channel=True,
                  plotting_style_reference='studies/1LJ_CR/06_MuLJ==1_CV_CR_MC_Distribution.ipynb',
                  background_alpha=.6, signal_linewidth=2.5,
                  MC_stat_display='Total background and signal sqrt(sumw2) error bars; unchanged moments',
                  displayed_quantity='Expected events per native bin (sumw); no bin-width division',
                  overflow_and_underflow_preserved_in_table_only=True,
                  both_signal_curves_solid=True,
                  stack_order=list(PROCESSES))
    return fig, transformed, checks
