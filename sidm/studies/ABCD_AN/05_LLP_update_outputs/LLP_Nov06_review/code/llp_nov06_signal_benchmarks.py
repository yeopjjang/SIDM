"""A backup table of named signal hypotheses in the fixed nominal A regions.

Use frozen MC moments and their stored production normalization, without reading
events, evaluating Data A, or applying cross sections for a second time.
"""
from pathlib import Path
import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from llp_nov06_common import STYLE, cms_label, load_table


MASSES = (200, 500, 800, 1000)
CHOICES = {
    'two_mu': dict(decay='2Mu2E', case='fixed_A_angle_buffer', m_ZD=1.2,
                   ctau=(4.8, 1.9, 1.2, .96), a_phi=2.6, c_phi=2.4),
    'four_mu': dict(decay='4Mu', case='current', m_ZD=5.,
                    ctau=(20., 8., 5., 4.), a_phi=2., c_phi=2.),
}


def _decode(sample):
    decay, mass, dark, ctau = sample.split('_')
    number = lambda value, suffix: float(value.removesuffix(suffix).replace('p', '.'))
    return decay, number(mass, 'GeV'), number(dark, 'GeV'), number(ctau, 'mm')


def make_signal_benchmark_table(root):
    """Return the backup figure, eight precise numerical rows and checks."""
    root = Path(root).resolve()
    normalization_path = root / '06_4MU_signal_yield_safety_outputs/tables/normalization.csv'
    grid_path = root / '06_4MU_signal_yield_safety_outputs/tables/signal_yields.csv'
    inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (normalization_path, grid_path)}
    normalization = pd.read_csv(normalization_path, float_precision='round_trip').set_index('sample')
    grid = pd.read_csv(grid_path, float_precision='round_trip')
    grid = grid.loc[grid.scope.eq('nominal_DD') & grid.region.eq('A')].set_index('sample')
    assert normalization.index.is_unique and grid.index.is_unique
    sidecars = root.parent / 'ABCD_plane_summary/ABCD_6D_inclusive_eHEM_skimv1_v1_signal_merged_samples_v1'
    rows = []
    for channel, spec in CHOICES.items():
        source_path = root / '05_LLP_update_outputs/tables' / (channel + '_cases_signal_regions.csv')
        inputs[str(source_path)] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        source = load_table(root, channel + '_cases_signal_regions')
        source = source.loc[source['case'].eq(spec['case']) & source.plane.eq('DD') &
                            source.region.eq('A') & source['sample'].str.startswith(spec['decay'] + '_')].copy()
        for mass, lifetime in zip(MASSES, spec['ctau']):
            matches = []
            for index, sample in source['sample'].items():
                decay, m_B, m_ZD, ctau = _decode(sample)
                if m_B == mass and m_ZD == spec['m_ZD'] and ctau == lifetime:
                    matches.append(index)
            assert len(matches) == 1
            row = source.loc[matches[0]]
            assert bool(row.matching_decay)
            for field, value in dict(a_iso=.3, b_iso=.3, a_phi=spec['a_phi'],
                                     c_phi=spec['c_phi'], mass_low=150.).items():
                np.testing.assert_allclose(row[field], value, rtol=0, atol=1e-12)
            assert np.isposinf(row.mass_high)
            np.testing.assert_allclose(row.S_error ** 2, row.var_S, rtol=1e-12, atol=1e-14)
            assert np.isfinite([row.S, row.var_S]).all() and row.S >= 0 and row.var_S >= 0
            norm = normalization.loc[row['sample']]
            assert bool(norm.production_normalization_reused)
            assert not bool(norm.additional_xsec_or_lumi_applied)
            np.testing.assert_allclose(norm.lumi_pb, 59830., rtol=0, atol=0)
            grid_row = grid.loc[row['sample']]
            np.testing.assert_allclose(grid_row.lab_Lxy_cm, 30., rtol=0, atol=0)
            if channel == 'four_mu':
                np.testing.assert_allclose([grid_row.S, grid_row.var_S], [row.S, row.var_S], rtol=1e-12)
            sidecar = sidecars / (row['sample'] + '.meta.yaml')
            content = sidecar.read_bytes()
            inputs[str(sidecar)] = hashlib.sha256(content).hexdigest()
            metadata = yaml.safe_load(content)
            assert not metadata['unweighted_hist']
            entries = metadata['samples']
            assert len(entries) == 1 and entries[0]['name'] == row['sample']
            cross_section = float(entries[0]['xsec_pb'])
            np.testing.assert_allclose(cross_section, norm.configured_xsec_pb_if_present, rtol=1e-12)
            rows.append(dict(channel=channel, sample=row['sample'], m_B_GeV=mass,
                m_ZD_GeV=spec['m_ZD'], ctau_mm=lifetime, stored_lab_Lxy_grid_cm=30.,
                case=spec['case'], plane='DD', region='A', mass_low=150., mass_high=np.inf,
                a_iso=.3, b_iso=.3, a_phi=spec['a_phi'], c_phi=spec['c_phi'],
                partner_iso_low=0., partner_iso_high=.5,
                expected_signal_yield=float(row.S), variance=float(row.var_S),
                MC_stat_error=float(row.S_error), model_cross_section_fb=1000.*cross_section,
                luminosity_fb=float(norm.lumi_pb)/1000., production_normalization_reused=True,
                additional_cross_section_or_luminosity_applied=False,
                nominal_data_A_evaluated=False, selection_changed=False,
                source_table=str(root / '05_LLP_update_outputs/tables' / (channel + '_cases_signal_regions.csv')),
                normalization_source=str(normalization_path), grid_source=str(grid_path),
                production_sidecar=str(sidecar)))
    table = pd.DataFrame(rows)
    for mass in MASSES:
        selected = table.loc[table.m_B_GeV.eq(mass)]
        assert len(selected) == 2
        np.testing.assert_allclose(selected.model_cross_section_fb, selected.model_cross_section_fb.iloc[0])
    assert inputs == {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in inputs}
    checks = dict(benchmark_rows=len(table), one_hypothesis_per_mass_per_channel=True,
        parents_GeV=list(MASSES), original_MC_moments_reused=True,
        MC_stat_error_is_sqrt_sumw2=True, nominal_DD_mass_150_to_infinity=True,
        current_WPs_and_partner_isolation_preserved=True,
        matching_generated_decay_only=True, stored_model_normalization_reused=True,
        no_additional_xsec_or_luminosity=True, luminosity_fb=59.83,
        same_stored_lifetime_grid_column_cm=30.,
        proper_ctau_values_are_not_identical=True,
        no_nominal_data_A_evaluated=True, no_event_files_opened=True,
        input_sha256=inputs, input_files_unchanged=True,
        selection='Fixed mass and dark-photon mass; same stored lifetime-grid column as the existing 800 GeV references',
        uncertainty='sqrt(sumw2); MC statistics only')
    with plt.rc_context(STYLE):
        figure = _figure(table)
    return figure, table, checks


def _figure(table):
    """Put both explicitly named benchmark series into one compact backup table."""
    figure = plt.figure(figsize=(16., 6.7), dpi=180, facecolor='white')
    figure.text(.5, .957, 'Representative Signal Yields in Nominal Region A',
                fontsize=20, ha='center', va='center', fontweight='bold')
    label_ax = figure.add_axes([.04, .838, .92, .02])
    label_ax.set_axis_off()
    cms_label(label_ax, data=False)
    figure.text(.5, .862, r'Nominal DD, $M_{\mathrm{LJ,LJ}}\geq150$ GeV',
                fontsize=13, ha='center', va='center')
    figure.text(.96, .862, r'$59.83\ \mathrm{fb}^{-1}$ (13 TeV)',
                fontsize=11, ha='right', va='center')
    widths = [.13, .13, .13, .24, .13, .24]
    figure.text(.04 + .92 * (.26 + .37/2), .763,
                r'$2\mu2e$, $m_{Z_d}=1.2$ GeV', fontsize=16, ha='center', va='center')
    figure.text(.04 + .92 * (.63 + .37/2), .763,
                r'$4\mu$, $m_{Z_d}=5$ GeV', fontsize=16, ha='center', va='center')
    ax = figure.add_axes([.04, .345, .92, .36])
    ax.set_axis_off()
    records = []
    for mass in MASSES:
        two = table.loc[table.channel.eq('two_mu') & table.m_B_GeV.eq(mass)].iloc[0]
        four = table.loc[table.channel.eq('four_mu') & table.m_B_GeV.eq(mass)].iloc[0]
        records.append([str(mass), f'{two.model_cross_section_fb:g}',
                        f'{two.ctau_mm:g}', _yield_text(two),
                        f'{four.ctau_mm:g}', _yield_text(four)])
    labels = [r'$m_{\mathcal{B}}$ [GeV]', r'$\sigma_{\rm model}$ [fb]',
              r'$c\tau$ [mm]', r'$S_A$ [events]', r'$c\tau$ [mm]', r'$S_A$ [events]']
    tab = ax.table(cellText=records, colLabels=labels, colWidths=widths,
                   cellLoc='center', colLoc='center', bbox=[0., 0., 1., 1.])
    tab.auto_set_font_size(False)
    tab.set_fontsize(15)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor('#C9CFD5')
        cell.set_linewidth(.7)
        if row == 0:
            cell.set_facecolor('#E8EDF1')
            cell.set_text_props(fontweight='bold')
        elif MASSES[row-1] == 800:
            cell.set_facecolor('#EDF4FA')
        else:
            cell.set_facecolor('white' if row % 2 else '#F8F9FA')
    figure.text(.5, .257,
                r'A: $I_\mu<0.30$; $|\Delta\phi_{\mathrm{LJ,LJ}}|\geq2.6$ ($2\mu2e$) '
                r'or $2.0$ ($4\mu$) rad; $0\leq I_{\rm partner}<0.5$.',
                fontsize=12, ha='center', va='center')
    figure.text(.5, .198,
                r'$4\mu$ uses the leading $\mu$-LJ isolation. '
                r'Stored model normalization; uncertainties are MC statistics only ($\sqrt{\sum w^2}$).',
                fontsize=11.5, ha='center', va='center')
    figure.text(.5, .122,
                'Benchmarks follow the same stored lifetime-grid column as the main-plot 800 GeV references; '
                r'proper $c\tau$ values are listed explicitly.',
                fontsize=10.5, ha='center', va='center', color='.35')
    return figure


def _yield_text(row):
    """Keep sub-event expectations legible while preserving full precision in CSV."""
    digits = 3 if row.expected_signal_yield < 5. else 2
    return rf'${row.expected_signal_yield:.{digits}f}\ \pm\ {row.MC_stat_error:.{digits}f}$'
