"""Re-render the already-public VR cells and scans without querying event data."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext
import numpy as np
import pandas as pd

from llp_nov06_common import (ANGLE_LABEL, ISO_LABEL, LEADING_ISO_LABEL,
    COLORS, bool_column, cms_label, load_table, style_axis)


STATES = ('PP', 'PD', 'DP')
X_EDGES = np.array([0., .3, .4, 1., 2.])
Y_EDGES = np.array([0., 2., 2.4, 2.6, np.pi])
SCAN_YLIM = (-.6, 3.3)
GOLD = '#A97B20'


def make_vr_data(root):
    """Keep the original combined-plane style; change only its color scale."""
    root = Path(root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from abcd_an_common import an_llp_planes__draw_plane as _draw_plane

    frame = load_table(root, 'shared_plane_data_cells')
    assert set(frame.channel) == {'two_mu', 'four_mu'}
    assert len(frame) == 96
    fig = plt.figure(figsize=(16., 9.), dpi=200, facecolor='white')
    fig.text(.5, .969, 'Validation Region Data', fontsize=22, fontweight='bold',
             ha='center', va='center')
    fig.text(.5, .915,
             r'Common $4\times4$ grid; isolation $\geq2$ included in the last displayed bin',
             ha='center', va='center', fontsize=12, color='.25')
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, .045],
                           left=.125, right=.91, bottom=.16,
                           top=.78, hspace=.5, wspace=.17)
    checks = {'input_cells': len(frame), 'no_new_data_queries': True,
              'zero_count_is_not_log_pseudocount': True,
              'separate_channel_color_scales': True,
              'new_nominal_data_A_evaluated': False,
              'style_reference': '05_LLP_update_outputs/figures/CMS_LABEL/both_channels_vr_data_2d.png',
              'original_layout_labels_and_boundaries_restored': True,
              'cell_yield_annotations': False}
    audit = []
    cms_texts = []
    for row_index, channel in enumerate(('two_mu', 'four_mu')):
        subset = frame.loc[frame.channel.eq(channel)]
        allowed = bool_column(subset, 'display_allowed')
        values = subset.loc[allowed, 'data'].to_numpy(float)
        assert np.isfinite(values).all() and (values >= 0).all()
        np.testing.assert_allclose(values, np.round(values), atol=1e-8, rtol=0)
        maximum = max(float(values.max()), 2.)
        norm = LogNorm(1., maximum)
        spec = dict(a_iso=.3, b_iso=.3,
                    a_phi=2.6 if channel == 'two_mu' else 2.,
                    c_phi=2.4 if channel == 'two_mu' else 2.)
        row_axes = []
        for column, state in enumerate(STATES):
            ax = fig.add_subplot(grid[row_index, column])
            row_axes.append(ax)
            part = subset.loc[subset.plane.eq(state)]
            assert len(part) == 16
            mesh = _draw_plane(ax, part, spec, channel, data=True, norm=norm)
            expected = part.pivot(index='iy', columns='ix', values='data').to_numpy()
            np.testing.assert_allclose(np.ma.getdata(mesh.get_array()).reshape(4, 4),
                                       expected, rtol=0, atol=0, equal_nan=True)
            np.testing.assert_array_equal(np.ma.getmaskarray(mesh.get_array()).reshape(4, 4),
                                          ~np.isfinite(expected))
            assert bool(norm(np.array([0.])).mask[0])
            for text in ax.texts:
                assert text.get_text() in 'ABCD' and len(text.get_text()) == 1
                text.set_fontsize(13)
            for patch in ax.patches:
                if not patch.get_fill() and patch.get_linestyle() == '--':
                    patch.set_linewidth(1.45)
                    patch.set_zorder(6)
            high_mass = float(part.mass_high.iloc[0])
            ax.set_title(rf'$150\leq M_{{\mathrm{{LJ,LJ}}}}<{high_mass:g}$ GeV',
                         fontsize=12.5, pad=8)
            if row_index == 0:
                fig.text(ax.get_position().x0 + ax.get_position().width / 2, .852,
                         state, ha='center', va='center', fontsize=18, fontweight='bold')
            ax.set(xlabel='', ylabel='')
            ax.tick_params(axis='both', labelsize=12)
            if column:
                ax.tick_params(labelleft=False)
            cms_texts.append((row_index, cms_label(ax, data=True)))
            canonical = load_table(root, 'two_mu_vr_abcd_uncertainties' if channel == 'two_mu'
                                   else 'four_mu_vr_abcd_uncertainties')
            reference = canonical.loc[canonical.plane.eq(state)].iloc[0]
            for region in 'ABCD':
                cells = part.loc[part.region.eq(region)]
                full = bool_column(cells, 'display_allowed').all()
                observed = float(cells.loc[bool_column(cells, 'display_allowed'), 'data'].sum())
                if full:
                    np.testing.assert_allclose(observed, float(reference[region]), rtol=0, atol=1e-8)
                audit.append(dict(channel=channel, plane=state, region=region,
                                  all_cells_public=bool(full), displayed_count=observed,
                                  canonical_public_count=float(reference[region])))
        position = row_axes[0].get_position()
        fig.text(.038, (position.y0 + position.y1) / 2,
                 r'$2\mu2e$' if row_index == 0 else r'$4\mu$',
                 fontsize=21, fontweight='bold', ha='center', va='center')
        fig.text(.507, position.y0-.038,
                 ISO_LABEL if row_index == 0 else LEADING_ISO_LABEL,
                 fontsize=14, ha='center', va='center')
        bar_ax = fig.add_subplot(grid[row_index, 3])
        bar = fig.colorbar(mesh, cax=bar_ax)
        ticks = [10.**power for power in range(int(np.floor(np.log10(maximum))) + 1)]
        bar.set_ticks(ticks)
        bar.ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        bar.ax.minorticks_off()
        bar.set_label('Data events / displayed bin', fontsize=12, labelpad=8)
        bar.ax.tick_params(labelsize=11, pad=3)
        checks[channel + '_positive_log_max'] = maximum
        checks[channel + '_public_zero_bins'] = int((values == 0).sum())
    fig.text(.091, .47, ANGLE_LABEL, fontsize=15, rotation=90,
             ha='center', va='center')
    handles = [Patch(facecolor='#FFE6A7', edgecolor='#B38B35', hatch='////',
                     label=r'Excluded angular buffer ($2\mu2e$)'),
               Patch(facecolor='none', edgecolor='#B38B35', ls='--', linewidth=1.45,
                     label=r'Additional bins released by $S_{\max}<1$')]
    if ((~bool_column(frame, 'display_allowed')) & (~bool_column(frame, 'is_buffer'))).any():
        handles.append(Patch(facecolor='#CCCCCC', edgecolor='.4', hatch='xx', label='Data not displayed'))
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.515, .074),
               ncol=len(handles), frameon=False, fontsize=12.5,
               handlelength=2.4, columnspacing=2.7)
    fig.text(.5, .025,
             'Color scales differ by channel; compare yields using the respective colorbars. White bins: 0 events.',
             fontsize=11.5, ha='center', va='center', color='.35')
    # Match the existing CMS_LABEL glyph positions without altering the data axes.
    from matplotlib.transforms import ScaledTranslation
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for row_index, texts in cms_texts:
        target_top = fig.bbox.height - (295 if row_index == 0 else 968)
        current_top = max(text.get_window_extent(renderer).y1 for text in texts[:2])
        offset = ScaledTranslation(0., (target_top-current_top)/fig.dpi, fig.dpi_scale_trans)
        for text in texts[:2]:
            text.set_transform(text.get_transform() + offset)
    checks['public_region_sums_unchanged'] = True
    return fig, pd.DataFrame(audit), checks


def _scan_inputs(root, family):
    if family == 'angular':
        names = ('two_mu_phiL_vr_data', 'four_mu_angular_vr_data_coarsened')
    else:
        names = ('two_mu_iso_vr_data_coarsened', 'four_mu_iso_vr_data_coarsened')
    frames = [load_table(root, name) for name in names]
    for frame in frames:
        if 'case' in frame:
            assert set(frame['case']) == {'current'}
        assert not frame.duplicated(['plane', 'scan_value']).any()
        if 'nominal_A_evaluated' in frame:
            assert not bool_column(frame, 'nominal_A_evaluated', False).any()
    return names, frames


def _ratio_values(frame):
    pred = frame.pred.to_numpy(float)
    ratio = frame.kappa.to_numpy(float)
    observation = frame.ratio_obs_error.to_numpy(float)
    relative = frame['prediction_relative_error' if 'prediction_relative_error' in frame
                     else 'pred_relative_error'].to_numpy(float)
    allowed = (bool_column(frame, 'mc_gate_pass') & bool_column(frame, 'display_allowed')).to_numpy()
    valid = allowed & np.isfinite(ratio) & np.isfinite(observation) & np.isfinite(relative) & (pred > 0)
    controls = frame[list('BCD')].to_numpy(float)
    zero = allowed & np.isfinite(controls).all(axis=1) & (controls == 0).any(axis=1)
    valid &= ~zero
    if valid.any():
        np.testing.assert_allclose(ratio[valid], frame.A.to_numpy(float)[valid] / pred[valid],
                                   rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(observation[valid], np.sqrt(frame.var_A.to_numpy(float)[valid]) / pred[valid],
                                   rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(frame.kappa_error.to_numpy(float)[valid] ** 2,
                                   observation[valid] ** 2 + ratio[valid] ** 2 * relative[valid] ** 2,
                                   rtol=1e-10, atol=1e-12)
    return ratio, observation, relative, allowed, valid, zero


def _draw_cartoon(ax, channel):
    """Show a fixed upper edge and a moving lower edge, or one common boundary."""
    left, right = .04, .96
    cut = .37
    if channel == 'two_mu':
        high, low, ref = .72, .42, .55
        ax.add_patch(Rectangle((left, low), right-left, high-low, facecolor='#FFF0C5',
                               edgecolor=GOLD, hatch='////', lw=.7))
        ax.axhline(high, color='#277DB5', ls='--', lw=1.2)
        ax.axhline(low, color='#277DB5', ls='--', lw=1.2)
        ax.axhline(ref, color='.45', ls=':', lw=.8)
        ax.annotate('', xy=(.87, low), xytext=(.87, ref),
                    arrowprops={'arrowstyle': '->', 'color': COLORS['signal'], 'lw': 1.8})
        ax.text(.98, high+.03, r'$\phi_H=2.6$ fixed', ha='right', fontsize=9)
        ax.text(.98, low-.07, r'Only $\phi_L$ moves', ha='right', fontsize=9)
        ax.text(.56, .615, 'Excluded', fontsize=8, ha='center', color='#785916')
        ax.text(.56, .565, 'angular interval', fontsize=8, ha='center', color='#785916')
    else:
        high = low = .55
        ax.axhline(high, color='#277DB5', ls='--', lw=1.2)
        ax.annotate('', xy=(.87, .73), xytext=(.87, .37),
                    arrowprops={'arrowstyle': '<->', 'color': COLORS['signal'], 'lw': 1.8})
        ax.text(.50, .085, 'No angular buffer', ha='center', fontsize=9)
    ax.axvline(cut, color='#277DB5', ls='--', lw=1.2)
    ax.add_patch(Rectangle((left, high), cut-left, .97-high, facecolor='#FBEFF0', edgecolor='none', zorder=-1))
    for letter, x, y in [('A', .2, (high+.97)/2), ('B', .65, (high+.97)/2),
                          ('C', .2, (low+.03)/2), ('D', .65, (low+.03)/2)]:
        ax.text(x, y, letter, fontsize=22, ha='center', va='center', fontweight='bold',
                color=COLORS['signal'] if letter == 'A' else '.1')
    ax.set(xlim=(left, right), ylim=(.03, .97), xticks=[cut], xticklabels=[r'$I_\mu=0.30$'],
           yticks=[], xlabel=ISO_LABEL if channel == 'two_mu' else LEADING_ISO_LABEL,
           ylabel=ANGLE_LABEL)
    ax.tick_params(direction='in')
    ax.text(.5, -.27, 'Schematic; not to scale', transform=ax.transAxes,
            ha='center', fontsize=8, color='.4')
    cms_label(ax, data=True)


def make_scan_summary(root, family):
    """Use a shared y range for both scan families and retain exact published points."""
    names, frames = _scan_inputs(root, family)
    angular = family == 'angular'
    fig = plt.figure(figsize=(16., 9.3 if angular else 8.8))
    fig.suptitle('Angular Boundary Scans' if angular else 'Isolation Boundary Scans',
                 fontsize=17, y=.985)
    handles = [Line2D([], [], color=COLORS['observed'], marker='o', ls='',
                      label='Observed / predicted (observation-only stat.)'),
               Patch(facecolor=COLORS['prediction'], alpha=.18,
                     label='B/C/D prediction statistical uncertainty'),
               Line2D([], [], color='.45', ls=':', marker='D', mfc=COLORS['observed'],
                      mec=COLORS['observed'], label='Reference boundary'),
               Line2D([], [], color='#16804A', marker='*', ms=8, ls='',
                      label=r'Additional VR points: $S_{\max}<1$'),
               Line2D([], [], color='.45', marker='v', mfc='none', ls='',
                      label='Zero control yield: ratio undefined'),
               Line2D([], [], color='.5', marker='x', ls='', label='MC screening not passed')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .947),
               ncol=3, frameon=False, fontsize=9)
    if not angular:
        fig.text(.5, .845,
                 r'$A,C:\ I_{\rm scan}<t\qquad B,D:\ I_{\rm scan}\geq t'
                 r'\qquad 0\leq I_{\rm partner}<0.5$ (fixed)',
                 ha='center', fontsize=11)
    audit = []
    checks = {'family': family, 'inputs': names, 'common_y_range': list(SCAN_YLIM),
              'statistical_error_definition_unchanged': True,
              'new_data_queries': 0, 'nominal_data_A_evaluated': False}
    overall_min, overall_max = np.inf, -np.inf
    for row_index, (channel, frame) in enumerate(zip(('two_mu', 'four_mu'), frames)):
        ypos = (.55 if angular else .515) if row_index == 0 else .145
        height = .235
        desc_y = .825 if row_index == 0 else .425
        if not angular and row_index == 0:
            desc_y = .802
        reference = (2.4 if channel == 'two_mu' else 2.) if angular else .3
        channel_label = r'$2\mu2e$' if row_index == 0 else r'$4\mu$'
        fig.text(.038, desc_y, channel_label, fontsize=18, va='center')
        if angular:
            desc = (r'Fix $\phi_H=2.6$ rad and scan only the buffer lower edge $\phi_L$.'
                    r'  Adopted value: $2.4$ rad.' if row_index == 0 else
                    r'Scan the common angular boundary without a buffer. Current reference: $2.0$ rad.')
            fig.text(.18, desc_y, desc, fontsize=10, va='center')
            cartoon = fig.add_axes([.055, ypos, .177, height])
            _draw_cartoon(cartoon, channel)
            lefts, width = (.29, .522, .754), .213
        else:
            desc = (r'Scan the $\mu$-LJ isolation threshold; fix $\phi_H=2.6$, $\phi_L=2.4$ rad.'
                    if row_index == 0 else
                    r'Scan the leading $\mu$-LJ isolation threshold; fix the angular boundary at $2.0$ rad.')
            fig.text(.18, desc_y, desc, fontsize=10, va='center')
            lefts, width = (.075, .385, .695), .28
        for column, (left, state) in enumerate(zip(lefts, STATES)):
            ax = fig.add_axes([left, ypos, width, height])
            part = frame.loc[frame.plane.eq(state)].sort_values('scan_value').copy()
            grid = part.scan_value.to_numpy(float)
            ratio, obs, pred, allowed, good, zero = _ratio_values(part)
            ax.plot(grid, np.where(good, ratio, np.nan), color=COLORS['observed'], lw=1.1)
            ax.errorbar(grid[good], ratio[good], yerr=obs[good], fmt='o',
                        color=COLORS['observed'], capsize=2, ms=3.6, lw=1., zorder=4)
            band = ax.fill_between(grid, np.where(good, 1-pred, np.nan),
                                   np.where(good, 1+pred, np.nan),
                                   color=COLORS['prediction'], alpha=.18, lw=0)
            # A single valid point still has a visible prediction band.
            isolated = good & ~np.r_[False, good[:-1]] & ~np.r_[good[1:], False]
            for idx in np.flatnonzero(isolated):
                coords = grid if angular else np.log(grid)
                distances = np.abs(coords-coords[idx]); distances = distances[distances > 0]
                half = .08 * distances.min() if len(distances) else .01
                edges = coords[idx] + np.array([-half, half])
                if not angular:
                    edges = np.exp(edges)
                ax.fill_between(edges, 1-pred[idx], 1+pred[idx],
                                color=COLORS['prediction'], alpha=.18, lw=0)
            for path in band.get_paths():
                if len(path.vertices):
                    xmin, xmax = path.vertices[:, 0].min(), path.vertices[:, 0].max()
                    assert not np.any((grid[~good] > xmin) & (grid[~good] < xmax))
            chosen = good & np.isclose(grid, reference, rtol=0, atol=1e-12)
            ax.plot(grid[chosen], ratio[chosen], 'D', color=COLORS['observed'], ms=5, zorder=5)
            ax.axhline(1., color=COLORS['prediction'], lw=1.)
            ax.axvline(reference, color='.45', ls=':', lw=1.)
            if angular:
                lo, hi = (.45, 2.65) if row_index == 0 else (.45, 3.05)
                xlabel = r'Buffer lower edge $\phi_L$ [rad]' if row_index == 0 else 'Common angular threshold [rad]'
                ax.set_xticks([.5, 1., 1.5, 2., 2.4, 2.6] if row_index == 0 else [.5, 1., 1.5, 2., 2.5, 3.])
            else:
                lo, hi = .045, .81
                xlabel = ISO_LABEL if row_index == 0 else LEADING_ISO_LABEL
                ax.set_xscale('log')
                ax.xaxis.set_major_locator(FixedLocator([.05, .1, .2, .3, .4, .5, .75]))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:g}'))
                ax.minorticks_off()
            mass_high = float(part.mass_high.iloc[0])
            ax.set(xlim=(lo, hi), ylim=SCAN_YLIM, xlabel=xlabel,
                   yticks=[0, 1, 2, 3])
            if column == 0:
                ax.set_ylabel('Obs. / Pred.')
            else:
                ax.tick_params(labelleft=False)
            ax.set_title(rf'{state} · $150\leq M_{{\mathrm{{LJ,LJ}}}}<{mass_high:g}$ GeV',
                         loc='right', fontsize=9, pad=7)
            style_axis(ax)
            ax.grid(axis='x', color='0.92', linewidth=.5)
            cms_label(ax, data=True)
            status = fig.add_axes([left, ypos-.080, width, .025], sharex=ax)
            status.set(ylim=(0., 1.), yticks=[])
            status.set_facecolor('#F6F6F6')
            status.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
            status.spines[:].set_visible(False)
            status.axhline(.5, color='.88', lw=.5)
            rescued = allowed & bool_column(part, 'rescued_by_signal_lt1', False).to_numpy()
            blocked = ~bool_column(part, 'mc_gate_pass').to_numpy()
            if rescued.any():
                status.plot(grid[rescued], np.full(rescued.sum(), .25), '*', color='#16804A', ms=7)
            if zero.any():
                status.plot(grid[zero], np.full(zero.sum(), .78), 'v', mfc='none', color='.4', ms=5)
            if blocked.any():
                status.plot(grid[blocked], np.full(blocked.sum(), .5), 'x', color='.5', ms=5)
            for index, row in part.iterrows():
                position = part.index.get_loc(index)
                audit.append(dict(family=family, channel=channel, plane=state,
                                  scan_value=float(row.scan_value), display_allowed=bool(allowed[position]),
                                  ratio_plotted=bool(good[position]), zero_control=bool(zero[position]),
                                  rescued_by_signal_lt1=bool(rescued[position]),
                                  reference_boundary=bool(chosen[position]),
                                  pred=float(row.pred), kappa=float(row.kappa),
                                  observation_ratio_error=float(obs[position]), prediction_relative_error=float(pred[position])))
            if good.any():
                lower = np.minimum(ratio[good]-obs[good], 1-pred[good]).min()
                upper = np.maximum(ratio[good]+obs[good], 1+pred[good]).max()
                overall_min, overall_max = min(overall_min, lower), max(overall_max, upper)
    assert SCAN_YLIM[0] < overall_min and overall_max < SCAN_YLIM[1]
    checks.update(minimum_uncertainty_extent=float(overall_min),
                  maximum_uncertainty_extent=float(overall_max),
                  no_points_or_uncertainties_clipped=True,
                  undefined_or_withheld_ratios_not_interpolated=True,
                  displayed_scan_points=sum(len(f) for f in frames))
    return fig, pd.DataFrame(audit), checks
