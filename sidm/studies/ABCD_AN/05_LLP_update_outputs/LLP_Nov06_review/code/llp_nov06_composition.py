"""Composition and weighted-MC support from frozen LLP report CSVs only.

The N_eff < 5 annotation is a presentation warning, not an analysis selection,
release criterion, or a change to the frozen ABCD definitions.
"""
from pathlib import Path
import hashlib

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from llp_nov06_common import COLORS, STYLE, cms_label, load_table, style_axis


PROCESSES = ('QCD', 'DY', 'TTJets', 'Diboson')
STATES = ('DD', 'PP', 'PD', 'DP')
REGIONS = tuple('ABCD')
LOW_STAT_NEFF = 5.0


def make_composition(root):
    """Return two figures, all 32 support cells, and numerical/provenance checks.

    No figure, table, cache, notebook, or event file is written by this helper.
    The standalone AN CSV supplies current-WP four-muon nominal components;
    the older notebook-04 composition is deliberately not substituted.
    """
    root = Path(root)
    paths = {
        'two_mu_components': root / '02_2MU2E_AN_extended_MJJ_outputs' /
            'tables/an_background_composition_table.csv',
        'two_mu_support': root / '05_LLP_update_outputs/tables/two_mu_composition_support.csv',
        'four_mu_components': root / '05_LLP_update_outputs/figures/AN/four_mu_vr_composition.csv',
        'four_mu_vr_components': root / '05_LLP_update_outputs/tables/four_mu_vr_composition.csv',
        'four_mu_support': root / '05_LLP_update_outputs/tables/four_mu_mc_support.csv',
    }
    for path in paths.values():
        if not path.is_file() or path.is_symlink():
            raise AssertionError(f'A frozen regular CSV input is required: {path}')
    two = pd.read_csv(paths['two_mu_components'], float_precision='round_trip')
    four = pd.read_csv(paths['four_mu_components'], float_precision='round_trip')
    two_support = load_table(root, 'two_mu_composition_support')
    four_support = load_table(root, 'four_mu_mc_support')
    four_vr = load_table(root, 'four_mu_vr_composition')
    for field, expected in (('a_iso', .3), ('b_iso', .3), ('a_phi', 2.), ('c_phi', 2.)):
        np.testing.assert_allclose(four_support[field], expected, rtol=0, atol=1e-12)
    if set(four_vr['case']) != {'current'}:
        raise AssertionError('Only the current four-muon reference is supported.')

    two_components, two_totals = _validate_components(two, has_total=True)
    four_components, four_totals = _validate_components(four, has_total=False)
    _check_support(two_totals, two_support, 'state', 'sumw', 'sumw2', 'neff')
    _check_support(four_totals, four_support, 'plane', 'background',
                   'var_background', 'neff_background')
    keys = ['state', 'region', 'component']
    expected_vr = four_vr.rename(columns={'plane': 'state', 'value': 'sumw',
                                          'variance': 'sumw2'})
    actual = four_components.loc[four_components.state.ne('DD')].set_index(keys)
    expected_vr = expected_vr.set_index(keys)
    pd.testing.assert_index_equal(actual.sort_index().index, expected_vr.sort_index().index)
    np.testing.assert_allclose(actual.sort_index()[['sumw', 'sumw2']],
                               expected_vr.sort_index()[['sumw', 'sumw2']],
                               rtol=1e-11, atol=1e-10)

    rows = []
    for channel, components, totals in (
            ('2mu2e', two_components, two_totals),
            ('4mu', four_components, four_totals)):
        for state in STATES:
            mass_high = np.inf if state == 'DD' else (800. if channel == '2mu2e'
                                                       and state in ('PP', 'PD') else 400.)
            for region in REGIONS:
                total = totals.loc[(state, region)]
                part = components.loc[components.state.eq(state) &
                                      components.region.eq(region)].set_index('component')
                np.testing.assert_allclose(part.mass_low, 150., rtol=0, atol=1e-12)
                np.testing.assert_allclose(part.mass_high.fillna(np.inf), mass_high,
                                           rtol=0, atol=1e-12)
                neff = float(total['sumw'] ** 2 / total['sumw2'])
                row = dict(channel=channel, state=state, region=region,
                           mass_low=150., mass_high=mass_high,
                           sumw=float(total['sumw']), sumw2=float(total['sumw2']),
                           stat_error=float(np.sqrt(total['sumw2'])), neff=neff,
                           low_mc_statistics_display_only=bool(neff < LOW_STAT_NEFF),
                           display_neff_threshold=LOW_STAT_NEFF,
                           neff_is_raw_count=False,
                           selection_changed=False)
                for process in PROCESSES:
                    value, variance = part.loc[process, ['sumw', 'sumw2']]
                    row[process + '_sumw'] = float(value)
                    row[process + '_sumw2'] = float(variance)
                    row[process + '_fraction'] = float(value / total['sumw'])
                rows.append(row)
    support = pd.DataFrame(rows)
    low = support.loc[support.low_mc_statistics_display_only]
    checks = dict(
        frozen_csv_inputs_only=True, original_DATA_files_opened=0,
        original_MC_files_opened=0, cache_created=False,
        region_cells=len(support), component_cells=len(two_components) + len(four_components),
        two_mu_source_Total_rows_excluded_from_sum=int(two.component.eq('Total').sum()),
        each_process_counted_once=True, process_sum_matches_source_totals=True,
        process_sum_matches_all_32_support_cells=True,
        four_mu_current_VR_components_match=True,
        all_ABCD_cells_examined=True, uncertainty='sqrt(sumw2)',
        neff_definition='sumw**2 / sumw2; effective entries, not raw event counts',
        low_statistics_threshold_display_only=LOW_STAT_NEFF,
        selections_or_masks_changed=False, negative_process_yields_clipped=False,
        low_statistics_cell_count=len(low),
        low_statistics_cells=low[['channel', 'state', 'region', 'neff']].to_dict('records'),
        inputs={name: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                for name, path in paths.items()})
    with plt.rc_context(STYLE):
        main = _composition_figure(support)
        backup = _support_figure(support)
    return main, backup, support, checks


def _validate_components(frame, has_total):
    """Require four exclusive components and preserve both weighted moments."""
    keys = ['state', 'region']
    expected_components = set(PROCESSES) | ({'Total'} if has_total else set())
    if set(frame.component) != expected_components:
        raise AssertionError('Unexpected process category in frozen composition.')
    if set(frame.state) != set(STATES) or set(frame.region) != set(REGIONS):
        raise AssertionError('All four states and all ABCD regions are required.')
    components = frame.loc[frame.component.isin(PROCESSES)].copy()
    if (components.duplicated(keys + ['component']).any() or
            len(components) != 64 or
            not components.groupby(keys).size().eq(4).all()):
        raise AssertionError('Every ABCD cell must contain each process exactly once.')
    if (not np.isfinite(components[['sumw', 'sumw2']]).all().all() or
            components[['sumw', 'sumw2']].lt(0).any().any()):
        raise AssertionError('Fraction bars require finite nonnegative stored moments; no clipping is applied.')
    mass = components.groupby(keys)[['mass_low', 'mass_high']].first()
    for state in STATES:
        selected = components.loc[components.state.eq(state)]
        np.testing.assert_allclose(selected.mass_low, 150., rtol=0, atol=1e-12)
        expected_high = np.inf if state == 'DD' else float(mass.loc[(state, 'A'), 'mass_high'])
        actual_high = selected.mass_high.fillna(np.inf)
        np.testing.assert_allclose(actual_high, expected_high, rtol=0, atol=1e-12)
    totals = components.groupby(keys)[['sumw', 'sumw2']].sum().sort_index()
    if totals.le(0).any().any():
        raise AssertionError('A nonpositive total weighted moment requires explicit handling.')
    if has_total:
        reference = frame.loc[frame.component.eq('Total')].set_index(keys).sort_index()
        if len(reference) != 16 or not reference.index.is_unique:
            raise AssertionError('Exactly one separate validation Total per cell is required.')
        np.testing.assert_allclose(totals, reference[['sumw', 'sumw2']], rtol=1e-11, atol=1e-10)
    else:
        for _, row in components.iterrows():
            total = totals.loc[(row.state, row.region)]
            np.testing.assert_allclose([row.total, row.total_error ** 2],
                                       total[['sumw', 'sumw2']], rtol=1e-11, atol=1e-10)
    for _, row in components.iterrows():
        np.testing.assert_allclose(row.fraction,
                                  row.sumw / totals.loc[(row.state, row.region), 'sumw'],
                                  rtol=1e-11, atol=1e-12)
    return components, totals


def _check_support(totals, frame, state_field, value_field, variance_field, neff_field):
    reference = frame.rename(columns={state_field: 'state'}).set_index(['state', 'region']).sort_index()
    if not reference.index.is_unique or len(reference) != 16:
        raise AssertionError('The support reference must contain 16 distinct ABCD cells.')
    pd.testing.assert_index_equal(totals.index, reference.index)
    np.testing.assert_allclose(totals, reference[[value_field, variance_field]],
                               rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(totals.sumw ** 2 / totals.sumw2,
                               reference[neff_field], rtol=1e-11, atol=1e-10)


def _panel_title(channel, state):
    upper = np.inf if state == 'DD' else (800. if channel == '2mu2e' and state in ('PP', 'PD') else 400.)
    mass = (r'$M_{\mathrm{LJ,LJ}}\geq150$ GeV' if np.isinf(upper) else
            rf'$150\leq M_{{\mathrm{{LJ,LJ}}}}<{upper:g}$ GeV')
    return ('Nominal DD' if state == 'DD' else state) + '\n' + mass


def _figure_grid(title):
    fig, axes = plt.subplots(2, 4, figsize=(18., 8.3), squeeze=False)
    fig.subplots_adjust(left=.075, right=.995, bottom=.13, top=.82,
                        wspace=.17, hspace=.72)
    fig.suptitle(title, fontsize=18, y=.985)
    for row, channel in enumerate(('2mu2e', '4mu')):
        for col, state in enumerate(STATES):
            ax = axes[row, col]
            style_axis(ax)
            cms_label(ax, data=False)
            ax.set_title(_panel_title(channel, state), pad=29,
                         color='#B32424' if state == 'DD' else 'black')
        pos = axes[row, 0].get_position()
        fig.text(.025, (pos.y0 + pos.y1) / 2,
                 r'$2\mu2e$' if row == 0 else r'$4\mu$',
                 rotation=90, ha='center', va='center', fontsize=17)
    return fig, axes


def _composition_figure(frame):
    fig, axes = _figure_grid('Simulated Background Composition')
    for row, channel in enumerate(('2mu2e', '4mu')):
        for col, state in enumerate(STATES):
            ax = axes[row, col]
            part = frame.loc[frame.channel.eq(channel) & frame.state.eq(state)].set_index('region').loc[list(REGIONS)]
            bottom = np.zeros(4)
            for process in PROCESSES:
                height = part[process + '_fraction'].to_numpy(float)
                ax.bar(np.arange(4), height, bottom=bottom, color=COLORS[process],
                       edgecolor='white', linewidth=.45, width=.67)
                bottom += height
            np.testing.assert_allclose(bottom, 1., rtol=1e-12, atol=1e-12)
            low = part.low_mc_statistics_display_only.to_numpy(bool)
            ax.bar(np.arange(4)[low], np.ones(low.sum()), width=.67,
                   facecolor='none', edgecolor='0.15', hatch='///', linewidth=.55)
            labels = [rf'{region}' + '\n' + rf'$N_{{\mathrm{{eff}}}}={part.loc[region, "neff"]:.1f}$'
                      for region in REGIONS]
            ax.set(xticks=np.arange(4), xticklabels=labels, ylim=(0., 1.16),
                   yticks=[0., .25, .5, .75, 1.], xlim=(-.6, 3.6))
            ax.tick_params(axis='x', labelsize=10)
            if col == 0:
                ax.set_ylabel('Background MC fraction')
            else:
                ax.tick_params(labelleft=False)
            if low.any():
                ax.text(.5, .975, 'Low MC statistics: ' + ', '.join(np.array(REGIONS)[low]),
                        transform=ax.transAxes, ha='center', va='top', color='0.2', fontsize=10)
    handles = [Patch(facecolor=COLORS[p], label=p) for p in PROCESSES]
    handles += [Patch(facecolor='white', edgecolor='0.15', hatch='///',
                      label=r'Low MC statistics: $N_{\mathrm{eff}}<5$')]
    fig.legend(handles=handles, ncol=5, loc='upper center', bbox_to_anchor=(.535, .955),
               frameon=False, fontsize=10)
    fig.text(.535, .035,
             r'$N_{\mathrm{eff}}=(\sum w)^2/\sum w^2$ (effective entries, not raw counts). '
             r'Hatching at $N_{\mathrm{eff}}<5$ is a display warning; no selection or mask changes.',
             ha='center', va='center', fontsize=10)
    return fig


def _yield_label(value, error):
    return f'{value:.3g} ± {error:.3g}'


def _support_figure(frame):
    fig, axes = _figure_grid('Weighted MC Statistical Support')
    for row, channel in enumerate(('2mu2e', '4mu')):
        for col, state in enumerate(STATES):
            ax = axes[row, col]
            part = frame.loc[frame.channel.eq(channel) & frame.state.eq(state)].set_index('region').loc[list(REGIONS)]
            ax.grid(False)
            ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
            for spine in ax.spines.values():
                spine.set_visible(False)
            cells = [[r, _yield_label(part.loc[r, 'sumw'], part.loc[r, 'stat_error']),
                      f'{part.loc[r, "neff"]:.1f}'] for r in REGIONS]
            table = ax.table(cellText=cells,
                             colLabels=['Region', 'MC yield ± stat.', r'$N_{\mathrm{eff}}$'],
                             cellLoc='center', colWidths=[.16, .60, .24],
                             bbox=(0., .035, 1., .91))
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            for (ir, ic), cell in table.get_celld().items():
                cell.set_edgecolor('0.78')
                cell.set_linewidth(.5)
                if ir == 0:
                    cell.set_facecolor('0.93')
                    cell.set_text_props(weight='bold', fontsize=10)
                elif part.iloc[ir - 1].low_mc_statistics_display_only:
                    cell.set_facecolor('#FFF0D5')
                    if ic == 2:
                        cell.set_text_props(weight='bold')
    fig.text(.535, .91,
             r'$\sigma_{\mathrm{stat}}=\sqrt{\sum w^2}$; '
             r'$N_{\mathrm{eff}}=(\sum w)^2/\sum w^2$',
             ha='center', fontsize=12)
    fig.text(.535, .035,
             r'Shaded rows: $N_{\mathrm{eff}}<5$, for statistical context only. '
             r'Weighted expected yields and effective entries are not raw event counts.',
             ha='center', va='center', fontsize=10)
    return fig
