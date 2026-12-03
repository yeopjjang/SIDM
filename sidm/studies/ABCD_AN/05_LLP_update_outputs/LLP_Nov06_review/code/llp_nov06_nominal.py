"""Nominal counting summary from the released 05 CSVs only.

No observed A value is requested or inferred. A signal values always refer to
the two explicitly named benchmarks, rather than a regional model envelope.
"""
from math import erf, sqrt

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import chi2

from llp_nov06_common import COLORS, cms_label, load_table, style_axis


PREDICTION_COLOR = '#7A4C9F'
BENCHMARKS = {
    '2mu2e': ('2Mu2E_800GeV_1p2GeV_1p2mm', 800., 1.2, 1.2),
    '4mu': ('4Mu_800GeV_5p0GeV_5p0mm', 800., 5., 5.),
}
SPECS = {
    '2mu2e': dict(a_iso=.3, b_iso=.3, a_phi=2.6, c_phi=2.4),
    '4mu': dict(a_iso=.3, b_iso=.3, a_phi=2., c_phi=2.),
}


def make_nominal(root):
    """Return the figure, numerical rows and boolean consistency checks."""
    rows, records = _inputs(root)
    checks = {
        'released_controls_reproduce_66_17_29_and_3_0_0': True,
        'nominal_A_data_never_used_or_inferred': True,
        'nominal_mass_is_150_to_infinity_for_both_channels': True,
        'current_WPs_and_partner_isolation_preserved': True,
        'single_explicit_benchmarks_used_without_signal_envelope': True,
        'unweighted_control_Garwood_intervals_match_05': True,
        'background_and_signal_MC_errors_are_sqrt_sumw2': True,
        'four_mu_data_prediction_is_undefined_for_D_zero': True,
        'two_mu_raw_prediction_and_first_order_error_match_05': True,
    }
    with plt.rc_context({'font.size': 11, 'axes.titlesize': 12,
                         'axes.labelsize': 12, 'xtick.labelsize': 10,
                         'ytick.labelsize': 10}):
        figure, axes = plt.subplots(2, 2, figsize=(14., 8.8))
        figure.subplots_adjust(left=.078, right=.982, bottom=.12, top=.805,
                               hspace=.48, wspace=.24)
        for index, channel in enumerate(('2mu2e', '4mu')):
            control_ax, expectation_ax = axes[index]
            own = rows[channel]
            _draw_controls(control_ax, own)
            _draw_expectation(expectation_ax, own, channel)
            for ax in (control_ax, expectation_ax):
                style_axis(ax)
                ax.tick_params(axis='both', labelsize=10)
                ax.set_ylabel('Events', fontsize=12)
                cms_label(ax, data=True)
            top = control_ax.get_position().y1
            label = r'$2\mu2e$' if channel == '2mu2e' else r'$4\mu$'
            condition = (r'$I_\mu=0.3$, $\phi_H=2.6$, $\phi_L=2.4$ rad'
                         if channel == '2mu2e' else
                         r'Leading $I_\mu=0.3$, angular threshold $2.0$ rad')
            figure.text(.078, top+.051, label, fontsize=15, weight='bold',
                        ha='left', va='center')
            figure.text(.19, top+.051, condition, fontsize=11,
                        ha='left', va='center')
        for ax, text in zip(axes[0], ('B/C/D controls', 'A-region expectations')):
            position = ax.get_position()
            figure.text((position.x0+position.x1)/2, .902, text,
                        fontsize=12, weight='bold', ha='center', va='center')
        figure.text(.5, .976, 'Nominal ABCD yields', fontsize=16,
                    weight='bold', ha='center', va='center')
        figure.text(.5, .942,
                    r'DD, $M_{\mathrm{LJ,LJ}}\geq150$ GeV; '
                    r'$0\leq I_{\mathrm{partner}}<0.5$; nominal Data A blinded',
                    fontsize=11, ha='center', va='center')
        handles = [
            Line2D([], [], color=COLORS['observed'], marker='o', ls='',
                   label='Data controls (68% Poisson)'),
            Line2D([], [], color=COLORS['background'], marker='s', ls='',
                   label='Background MC (stat.)'),
            Line2D([], [], color=PREDICTION_COLOR, marker='D', ls='',
                   label='Data B/C/D prediction (stat.)'),
            Line2D([], [], color=COLORS['signal'], marker='^', ls='',
                   label='Signal benchmark (stat.)'),
        ]
        figure.legend(handles=handles, loc='center', bbox_to_anchor=(.53, .046),
                      ncol=4, frameon=False, fontsize=10, handlelength=1.3,
                      columnspacing=1.6)
    return figure, pd.DataFrame(records), checks


def _inputs(root):
    result, records = {}, []
    two_data = load_table(root, 'two_mu_cases_nominal_data')
    two_data = two_data.loc[two_data['case'].eq('fixed_A_angle_buffer')]
    if len(two_data) != 1:
        raise AssertionError('The fixed two-muon nominal B/C/D row is required.')
    two = two_data.iloc[0]
    if two.nominal_A_evaluated or not two.display_allowed:
        raise AssertionError('Two-muon controls must be public with A protected.')
    four_data = load_table(root, 'four_mu_nominal_data_controls')
    four_data = four_data.set_index('region').loc[list('BCD')]
    if (four_data.nominal_A_evaluated.any() or not four_data.observed.all() or
            four_data.zero_is_mask_placeholder.any()):
        raise AssertionError('Four-muon controls must be measured without A.')
    for channel, observed in (('2mu2e', two_data), ('4mu', four_data)):
        for field, value in SPECS[channel].items():
            np.testing.assert_allclose(observed[field], value, rtol=0, atol=0)
        np.testing.assert_allclose(observed.mass_low, 150., rtol=0, atol=0)
        if not np.isposinf(observed.mass_high).all():
            raise AssertionError('Released nominal controls must use M >= 150 without an upper bound.')
    np.testing.assert_allclose(four_data.partner_iso_low, 0., rtol=0, atol=0)
    np.testing.assert_allclose(four_data.partner_iso_high, .5, rtol=0, atol=0)
    four_prediction = load_table(root, 'four_mu_nominal_background_prediction')
    if len(four_prediction) != 1:
        raise AssertionError('One fixed-WP nominal four-muon prediction row is required.')
    four_prediction = four_prediction.iloc[0]
    np.testing.assert_array_equal(four_prediction[list('BCD')].to_numpy(float),
                                  four_data['data'].to_numpy(float))
    if (four_prediction.nominal_DATA_A_evaluated or
            np.isfinite(four_prediction.A) or
            np.isfinite(four_prediction.pred) or
            four_prediction.prediction_status != 'UNDEFINED_D_ZERO'):
        raise AssertionError('Four-muon A and zero-denominator prediction must remain unassigned.')
    two_prediction = load_table(root, 'two_mu_nominal_prediction').iloc[0]
    for channel, prefix, case in (
            ('2mu2e', 'two_mu', 'fixed_A_angle_buffer'),
            ('4mu', 'four_mu', 'current')):
        background = load_table(root, prefix+'_cases_mc_regions')
        background = background.loc[background['case'].eq(case) &
                                    background.plane.eq('DD')].copy()
        signals = load_table(root, prefix+'_cases_signal_regions')
        sample, parent_mass, dark_mass, lifetime = BENCHMARKS[channel]
        signal = signals.loc[signals['case'].eq(case) & signals.plane.eq('DD') &
                             signals['sample'].eq(sample)].copy()
        if len(background) != 4 or len(signal) != 4:
            raise AssertionError('Four current nominal regions per named benchmark are required.')
        for frame in (background, signal):
            for field, value in SPECS[channel].items():
                np.testing.assert_allclose(frame[field], value, rtol=0, atol=0)
            np.testing.assert_allclose(frame.mass_low, 150., rtol=0, atol=0)
            if not np.isposinf(frame.mass_high).all():
                raise AssertionError('Nominal expectations have no upper mass bound.')
        background = background.set_index('region').loc[list('ABCD')]
        signal = signal.set_index('region').loc[list('ABCD')]
        np.testing.assert_allclose(background.background_error**2,
                                   background.var_background, rtol=1e-11)
        np.testing.assert_allclose(signal.S_error**2, signal.var_S, rtol=1e-11)
        counts = (np.array([two['data_'+r] for r in 'BCD'], float)
                  if channel == '2mu2e' else four_data['data'].to_numpy(float))
        np.testing.assert_array_equal(counts, [66.,17.,29.] if channel == '2mu2e'
                                      else [3.,0.,0.])
        variance = (np.array([two['var_'+r] for r in 'BCD'], float)
                    if channel == '2mu2e' else four_data.variance.to_numpy(float))
        np.testing.assert_array_equal(variance, counts)
        low, high = _poisson_intervals(counts)
        if channel == '4mu':
            np.testing.assert_allclose(low, four_data.poisson_68_low, rtol=1e-11,
                                       atol=1e-12)
            np.testing.assert_allclose(high, four_data.poisson_68_high, rtol=1e-11,
                                       atol=1e-12)
        b, c, d = counts
        prediction = b*c/d if d>0 else np.nan
        prediction_variance = ((c/d)**2*b+(b/d)**2*c+(b*c/d**2)**2*d
                               if d>0 else np.nan)
        prediction_error = np.sqrt(prediction_variance)
        if channel == '2mu2e':
            np.testing.assert_allclose([prediction,prediction_error],
                [two_prediction.raw_BC_over_D,two_prediction.stat_error], rtol=1e-11)
        result[channel] = dict(counts=counts, low=low, high=high,
            background=background, signal=signal, prediction=prediction,
            prediction_error=prediction_error,
            benchmark=(sample,parent_mass,dark_mass,lifetime))
        identity = dict(channel=channel, mass_low=150., mass_high=np.inf,
                        partner_iso_low=0., partner_iso_high=.5,
                        nominal_A_data_evaluated=False, **SPECS[channel])
        for index, region in enumerate('BCD'):
            records.append(dict(identity, panel='controls', region=region,
                source='Observed Data', sample='', value=counts[index],
                variance=counts[index], stat_error=np.sqrt(counts[index]),
                interval_low=low[index], interval_high=high[index],
                interval_method='Central 68.268949% Garwood',
                status='MEASURED_ZERO' if counts[index]==0 else 'MEASURED_NONZERO'))
        for region in 'ABCD':
            bg = background.loc[region]
            sg = signal.loc[region]
            records.append(dict(identity, panel='A expectations' if region=='A' else 'controls',
                region=region, source='Background MC', sample='Total background',
                value=bg.background, variance=bg.var_background,
                stat_error=bg.background_error, neff=bg.neff_background,
                status='STORED_WEIGHTED_EXPECTATION'))
            records.append(dict(identity, panel='A expectations' if region=='A' else 'reference signal controls, not plotted',
                region=region, source='Signal MC', sample=sample,
                value=sg.S, variance=sg.var_S, stat_error=sg.S_error,
                status='SINGLE_NAMED_BENCHMARK'))
        records.append(dict(identity, panel='A expectations', region='A',
            source='Prediction from Data B/C/D', sample='', value=prediction,
            variance=prediction_variance, stat_error=prediction_error,
            status='RAW_BC_OVER_D' if d>0 else 'UNDEFINED_D_ZERO'))
    return result, records


def _poisson_intervals(counts):
    counts = np.asarray(counts, float)
    if (counts<0).any() or not np.array_equal(counts,np.rint(counts)):
        raise AssertionError('Poisson intervals require nonnegative integer counts.')
    alpha = 1.-erf(1./sqrt(2.))
    low = np.zeros(len(counts))
    positive = counts>0
    low[positive] = .5*chi2.ppf(alpha/2.,2.*counts[positive])
    high = .5*chi2.ppf(1.-alpha/2.,2.*(counts+1.))
    np.testing.assert_allclose(high[counts==0],1.8410216450092634,rtol=1e-11)
    return low, high


def _draw_controls(ax, own):
    x = np.arange(3)
    counts, low, high = own['counts'], own['low'], own['high']
    ax.errorbar(x-.12, counts, yerr=[counts-low,high-counts], fmt='o',
                color=COLORS['observed'], capsize=4, ms=5.5, lw=1.2,
                clip_on=False, zorder=4)
    bg = own['background'].loc[list('BCD')]
    ax.errorbar(x+.12, bg.background, yerr=bg.background_error, fmt='s',
                color=COLORS['background'], capsize=4, ms=5, lw=1.2,
                clip_on=False, zorder=3)
    upper = max(float(high.max()),float((bg.background+bg.background_error).max()))
    for index, value in enumerate(counts):
        ax.annotate(f'{value:g}', (index-.12,high[index]), xytext=(0,5),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=10, color=COLORS['observed'])
    ax.set(xlim=(-.5,2.5), ylim=(0.,1.18*upper),
           xticks=x, xticklabels=list('BCD'))


def _draw_expectation(ax, own, channel):
    bg = own['background'].loc['A']
    sg = own['signal'].loc['A']
    prediction = own['prediction']
    error = own['prediction_error']
    maxima = [bg.background+bg.background_error,sg.S+sg.S_error]
    if np.isfinite(prediction):
        ax.errorbar([0],[prediction],yerr=[error],fmt='D',
                    color=PREDICTION_COLOR,capsize=4,ms=6,lw=1.2,zorder=4)
        maxima.append(prediction+error)
        ax.annotate(f'{prediction:.2f} ± {error:.2f}', (0,prediction+error),
                    xytext=(0,5),textcoords='offset points',ha='center',
                    va='bottom',fontsize=10,color=PREDICTION_COLOR)
    else:
        ax.axvspan(-.34,.34,color='.96',zorder=0)
        ax.text(0,.32,'Undefined\n(D = 0)',transform=ax.get_xaxis_transform(),
                ha='center',va='center',fontsize=11,color='.35')
    for x,value,sigma,color,marker in (
            (1,bg.background,bg.background_error,COLORS['background'],'s'),
            (2,sg.S,sg.S_error,COLORS['signal'],'^')):
        ax.errorbar([x],[value],yerr=[sigma],fmt=marker,color=color,
                    capsize=4,ms=6,lw=1.2,zorder=4)
        ax.annotate(f'{value:.2f} ± {sigma:.2f}',(x,value+sigma),
                    xytext=(0,5),textcoords='offset points',ha='center',
                    va='bottom',fontsize=10,color=color)
    sample,parent_mass,dark_mass,lifetime = own['benchmark']
    ax.text(.025,.96,
            rf'Signal: $m_{{\mathcal{{B}}}}={parent_mass:g}$ GeV, '
            rf'$m_{{Z_d}}={dark_mass:g}$ GeV'+'\n'+
            rf'$c\tau={lifetime:g}$ mm; model cross section',
            transform=ax.transAxes,ha='left',va='top',fontsize=9.7)
    ax.set(xlim=(-.5,2.5),ylim=(0.,1.27*max(maxima)),xticks=[0,1,2],
           xticklabels=['Data B/C/D\nprediction',
                        f'Background MC\n'+rf'$N_{{\mathrm{{eff}}}}={bg.neff_background:.2f}$',
                        'Signal\nbenchmark'])
