"""Overlay nominal controls from 05 (2mu2e) and 07 (4mu, phi=2.0).

Run directly to save a separate PNG beside the original boundary comparison.
The two source plots' count-error conventions are retained, as are the raw
BC/D estimates and first-order statistical errors. Only saved CSVs are read.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2


def main():
    output = Path(__file__).resolve().parent
    study = output.parents[2]
    two_path = study / '05_LLP_update_outputs/tables/two_mu_nominal_prediction.csv'
    selection_path = study / '05_LLP_update_outputs/tables/nominal_data_counting_handoff.csv'
    four_dir = study / '07_4mu_loose_displacement_outputs'
    counts_path = four_dir / 'tables/nominal_statistical_summary.csv'
    prediction_path = four_dir / 'tables/nominal_prediction.csv'
    metadata_path = four_dir / 'manifest.json'
    sources = (two_path, selection_path, counts_path, prediction_path, metadata_path)
    hashes = {str(p.relative_to(study)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sources}
    two = pd.read_csv(two_path, float_precision='round_trip').iloc[0]
    selection = pd.read_csv(selection_path, float_precision='round_trip')
    selection = selection.loc[selection.channel.eq('2mu2e')].iloc[0]
    four = pd.read_csv(counts_path, float_precision='round_trip').set_index('region').loc[list('BCD')]
    prediction = pd.read_csv(prediction_path, float_precision='round_trip').iloc[0]
    metadata = json.loads(metadata_path.read_text())['metadata']
    assert metadata['spec'] == dict(a_iso=0.3, a_phi=2.0, b_iso=0.3, c_phi=2.0)
    assert metadata['pixel_max'] == 3
    assert not selection.nominal_A_evaluated
    assert not four.nominal_DATA_A_evaluated.any()
    assert not prediction.nominal_DATA_A_evaluated
    assert pd.isna(prediction.Data_A)
    assert four.mc_gate_pass.all()
    assert (four.all_absolute_pass | four.all_relative_pass).all()
    np.testing.assert_array_equal(four[['a_iso', 'a_phi', 'b_iso', 'c_phi']],
                                  np.tile([0.3, 2.0, 0.3, 2.0], (3, 1)))
    np.testing.assert_array_equal(selection[['a_iso', 'a_phi', 'b_iso', 'c_phi']].to_numpy(float),
                                  [0.3, 2.6, 0.3, 2.4])
    np.testing.assert_array_equal(four.mass_low, [150, 150, 150])
    assert np.isposinf(four.mass_high).all()
    assert selection.mass_low == 150 and np.isposinf(selection.mass_high)

    controls = [two[['Data_B', 'Data_C', 'Data_D']].to_numpy(float), four['count'].to_numpy(float)]
    estimates = [(float(two.raw_BC_over_D), float(two.stat_error)),
                 (float(prediction.pred), float(prediction.pred_error))]
    np.testing.assert_array_equal(controls[0], selection[list('BCD')].to_numpy(float))
    np.testing.assert_array_equal(controls[1], prediction[list('BCD')].to_numpy(float))
    errors = [np.tile(np.sqrt(controls[0]), (2, 1)),
              four[['poisson_68_error_low', 'poisson_68_error_high']].to_numpy(float).T]
    alpha = 1 - float(four.poisson_CL.iloc[0])
    np.testing.assert_allclose(four.poisson_68_low,
                               0.5 * chi2.ppf(alpha / 2, 2 * controls[1]), rtol=1e-12)
    np.testing.assert_allclose(four.poisson_68_high,
                               0.5 * chi2.ppf(1 - alpha / 2, 2 * (controls[1] + 1)), rtol=1e-12)
    for values, (value, error) in zip(controls, estimates):
        b, c, d = values
        raw = b * c / d
        np.testing.assert_allclose([value, error],
                                   [raw, raw * np.sqrt(1 / b + 1 / c + 1 / d)], rtol=1e-12)

    style = {'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.labelsize': 12,
             'axes.spines.top': False, 'axes.spines.right': False,
             'axes.edgecolor': '#606975', 'text.color': '#1B2636',
             'figure.facecolor': 'white', 'savefig.facecolor': 'white'}
    rows = []
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(10.6, 5.8))
        fig.subplots_adjust(left=.085, right=.985, bottom=.20, top=.75)
        fig.text(.085, .955, 'Nominal control observations and raw background estimate',
                 fontsize=18, weight='bold', ha='left')
        fig.text(.085, .895, r'Nominal DD · $M_{\mathrm{LJ,LJ}}\geq150$ GeV',
                 fontsize=11, color='#455366')
        upper = 0.
        for channel, label, color, offset, count, count_errors, estimate, convention, source in zip(
                ('2mu2e', '4mu'), (r'$2\mu2e$', r'$4\mu$'), ('#0072B2', '#D55E00'),
                (-.12, .12), controls, errors, estimates,
                ('sqrt(N)', 'Central 68.27% Garwood'), (two_path, counts_path)):
            values = np.r_[count, estimate[0]]
            yerr = np.column_stack((count_errors, [estimate[1], estimate[1]]))
            ax.errorbar(np.arange(4) + offset, values, yerr=yerr, fmt='o',
                        color=color, label=label, capsize=3.5, ms=6, elinewidth=1.2)
            upper = max(upper, float((values + yerr[1]).max()))
            fig.text(.085 if channel == '2mu2e' else .55, .075,
                     label + rf': $P_A={estimate[0]:.2f}\pm{estimate[1]:.2f}$',
                     color=color, fontsize=11)
            for i, region in enumerate(('B', 'C', 'D', 'prediction_A')):
                rows.append(dict(channel=channel, quantity=region, value=values[i],
                                 error_low=yerr[0, i], error_high=yerr[1, i],
                                 error_method=convention if i < 3 else 'First-order Var(N)=N propagation',
                                 source_csv=str((source if i < 3 else
                                     two_path if channel == '2mu2e' else prediction_path).relative_to(study))))
        fig.legend(*ax.get_legend_handles_labels(), loc='upper left',
                   bbox_to_anchor=(.075, .855), ncol=2, frameon=False, fontsize=12)
        ax.axvline(2.5, color='#CCD2DB', lw=.9, ls='--')
        ax.set(xticks=range(4), xticklabels=['Observed B', 'Observed C', 'Observed D', r'Raw $P_A=BC/D$'],
               ylabel='Events', xlim=(-.5, 3.5), ylim=(0, 1.18 * upper))
        ax.grid(axis='y', color='#DDE3EB', lw=.7)
        ax.set_axisbelow(True)
        fig.text(.085, .025,
                 r'Controls: $2\mu2e$ uses $\sqrt{N}$; $4\mu$ uses central 68.27% Garwood intervals. '
                 'Raw BC/D: first-order statistical error.', fontsize=8.5, color='#667386')
        png = output / 'both_channels_nominal_controls_and_prediction_overlay.png'
        fig.savefig(png, dpi=180, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    pd.DataFrame(rows).to_csv(output / (png.stem + '.csv'), index=False)
    assert hashes == {str(p.relative_to(study)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sources}
    manifest = dict(source_sha256=hashes, two_mu_source='05', four_mu_source='07',
                    four_mu_selection={key: metadata[key] for key in
                                       ('spec', 'pixel_max', 'partner_isolation')},
                    source_count_error_conventions_preserved=True,
                    raw_prediction_and_errors_verified=True,
                    original_DATA_files_opened=0, nominal_DATA_A_evaluated=False)
    (output / (png.stem + '_validation.json')).write_text(json.dumps(manifest, indent=2) + '\n')
    print(png)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
