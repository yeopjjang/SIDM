"""Keep the 05 two-muon closure and use the 07 loose four-muon WP at phi=2.0.

Run this file directly to regenerate the standalone PNG and its numerical inputs.
Only the saved public VR CSVs are read; no event files are opened.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def main():
    output = Path(__file__).resolve().parents[1]
    study = output.parent
    two_path = output / 'tables/two_mu_vr_abcd_uncertainties.csv'
    four_path = study / '07_4mu_loose_displacement_outputs/tables/selected_data_closure.csv'
    manifest_path = four_path.parent.parent / 'manifest.json'
    metadata = json.loads(manifest_path.read_text())['metadata']
    assert metadata['spec'] == dict(a_iso=0.3, a_phi=2.0, b_iso=0.3, c_phi=2.0)
    assert metadata['pixel_max'] == 3
    assert metadata['partner_isolation'] == [0.0, 0.5]

    sources = (two_path, four_path, manifest_path)
    hashes = {str(p.relative_to(study)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sources}
    planes = ['PP', 'PD', 'DP']
    two = pd.read_csv(two_path, float_precision='round_trip').set_index('plane').loc[planes]
    four = pd.read_csv(four_path, float_precision='round_trip').set_index('plane').loc[planes]
    assert len(two) == len(four) == 3
    for name in ('mc_gate_pass', 'data_gate_pass', 'nominal_A_protection_pass',
                 'display_allowed', 'closure_computable', 'all_regions_pass'):
        assert four[name].eq(True).all(), name
    np.testing.assert_array_equal(four.pixel_max, [3, 3, 3])
    np.testing.assert_array_equal(four.signal_hypotheses, [120, 120, 120])
    np.testing.assert_array_equal(four[['a_iso', 'a_phi', 'b_iso', 'c_phi']],
                                  np.tile([0.3, 2.0, 0.3, 2.0], (3, 1)))
    np.testing.assert_array_equal(two[['mass_low', 'mass_high']],
                                  [[150, 800], [150, 800], [150, 400]])
    np.testing.assert_array_equal(four[['mass_low', 'mass_high']],
                                  [metadata['primary_windows'][p] for p in planes])
    fields = (list('ABCD') + ['var_A', 'var_B', 'var_C', 'var_D', 'pred',
              'pred_error', 'kappa', 'kappa_error', 'ratio_obs_error',
              'prediction_relative_error', 'mass_low', 'mass_high'])
    rows = []
    for channel, frame, path in [('2mu2e', two, two_path), ('4mu', four, four_path)]:
        # Recompute all displayed uncertainties from the four independent counts.
        pred = frame.B * frame.C / frame.D
        pred_var = pred**2 * (frame.var_B / frame.B**2 + frame.var_C / frame.C**2
                              + frame.var_D / frame.D**2)
        obs_error = np.sqrt(frame.var_A) / pred
        relative = np.sqrt(pred_var) / pred
        for actual, expected in [(frame.pred, pred), (frame.pred_error, np.sqrt(pred_var)),
                                 (frame.kappa, frame.A / pred),
                                 (frame.ratio_obs_error, obs_error),
                                 (frame.prediction_relative_error, relative),
                                 (frame.kappa_error**2,
                                  obs_error**2 + (frame.A / pred * relative)**2)]:
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
        part = frame[fields].reset_index()
        part.insert(0, 'channel', channel)
        part['source_csv'] = str(path.relative_to(study))
        rows.append(part)

    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 14,
                         'axes.labelsize': 16, 'axes.titlesize': 22,
                         'xtick.labelsize': 15, 'ytick.labelsize': 14,
                         'axes.edgecolor': '0.35', 'axes.linewidth': 0.8}):
        fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=True)
        fig.subplots_adjust(left=0.086, right=0.976, bottom=0.21, top=0.79, wspace=0.13)
        fig.suptitle('Validation Region Closure', fontsize=24, weight='bold', y=0.975)
        fig.legend(handles=[
            Line2D([], [], color='#222222', marker='o', ls='',
                   label='Observed / predicted (observation-only stat.)'),
            Patch(facecolor='#B32424', alpha=0.18,
                  label='B/C/D prediction uncertainty (stat.)')],
            loc='upper center', bbox_to_anchor=(0.53, 0.912),
            ncol=2, frameon=False, fontsize=14)
        for ax, frame, title in zip(axes, (two, four), (r'$2\mu2e$', r'$4\mu$')):
            for x, row in enumerate(frame.itertuples()):
                ax.fill_between([x - 0.34, x + 0.34],
                                1 - row.prediction_relative_error,
                                1 + row.prediction_relative_error,
                                color='#B32424', alpha=0.18, linewidth=0)
            ax.axhline(1, color='#B32424', linewidth=1.2)
            ax.errorbar(range(3), frame.kappa, yerr=frame.ratio_obs_error,
                        fmt='o', color='#222222', capsize=4, ms=7, lw=1.3)
            labels = [f'{p}\n{row.mass_low:g}–{row.mass_high:g}'
                      for p, row in zip(planes, frame.itertuples())]
            ax.set(xticks=range(3), xticklabels=labels, xlim=(-0.55, 2.55),
                   ylim=(-0.25, 2.25), title=title)
            ax.title.set_position((0.5, 1.05))
            ax.set_axisbelow(True)
            ax.grid(color='0.88', linewidth=0.7)
            ax.tick_params(axis='x', pad=10)
        axes[0].set_ylabel('Observed / predicted', labelpad=12)
        fig.text(0.53, 0.075, r'$M_{\mathrm{LJ,LJ}}$ range [GeV]', ha='center', fontsize=15)
        png = output / 'figures/both_channels_vr_closure_ratio.png'
        fig.savefig(png, dpi=200, facecolor='white')
        plt.close(fig)

    supplement = output / 'tables' / 'loose_4mu'
    supplement.mkdir(parents=True, exist_ok=True)
    csv = supplement / 'both_channels_vr_closure_ratio.csv'
    pd.concat(rows, ignore_index=True).to_csv(csv, index=False)
    assert hashes == {str(p.relative_to(study)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sources}
    validation = dict(
        source_sha256=hashes, two_mu_values_unchanged=True,
        four_mu_selection={key: metadata[key] for key in
                           ('spec', 'pixel_max', 'partner_isolation', 'primary_windows')},
        public_VR_gates_pass=True, independent_uncertainty_check_pass=True,
        observation_error='sqrt(var_A) / (B*C/D)',
        prediction_band='1 +/- sqrt(var_pred) / pred',
        original_DATA_files_opened=0, nominal_DATA_A_evaluated=False,
        output_png=str(png.relative_to(study)), output_csv=str(csv.relative_to(study)))
    (supplement / 'both_channels_vr_closure_ratio_validation.json').write_text(
        json.dumps(validation, indent=2) + '\n')
    print(png)
    print(pd.concat(rows, ignore_index=True)[
        ['channel', 'plane', 'mass_low', 'mass_high', 'kappa',
         'ratio_obs_error', 'prediction_relative_error']].to_string(index=False))


if __name__ == '__main__':
    main()
