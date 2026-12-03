"""Render the eight PNGs responding to the November 6 LLP presentation review.

Usage: python -B render_review.py --root /absolute/path/to/studies/ABCD_AN
No event files, report builders, or nominal-A observations are accessed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/LLP_Nov06_review/.mplconfig')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from llp_nov06_common import STYLE
from llp_nov06_baseline import make_baseline
from llp_nov06_composition import make_composition
from llp_nov06_data_plots import make_vr_data, make_scan_summary
from llp_nov06_nominal import make_nominal
from llp_nov06_signal_benchmarks import make_signal_benchmark_table


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def render(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    figures, tables = destination / 'figures', destination / 'tables'
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    protected = list((root / '05_LLP_update_outputs/tables').glob('*.csv'))
    protected.extend([
        root / '05_LLP_update_outputs/figures/AN/four_mu_vr_composition.csv',
        root / '02_2MU2E_AN_extended_MJJ_outputs/tables/an_background_composition_table.csv',
        root / '02_2MU2E_AN_extended_MJJ_outputs/cache/full_mc.pkl',
        root / '03_4MU_AN_outputs/cache/native_4mu.pkl',
        root / '05_LLP_update.ipynb',
        root / 'LLP_EXO_DongyubLee_SIDM_update_Nov_06_2026.pdf',
    ])
    before = {str(path): digest(path) for path in protected}
    checks, guide = {}, []

    def save(fig, name, slide, placement, purpose, caption, caution, source_tables):
        path = figures / (name + '.png')
        fig.canvas.draw()
        fig.savefig(path, dpi=200 if name == 'both_channels_vr_data_2d_log' else 150,
                    facecolor='white',
                    pil_kwargs={'compress_level': 8})
        plt.close(fig)
        guide.append(dict(slide=slide, placement=placement, output=path.name,
                          purpose_ko=purpose, slide_text_en=caption, caution_ko=caution,
                          source_tables=';'.join(source_tables), sha256=digest(path)))
        print(f'SAVED {path.name}', flush=True)

    with plt.rc_context(STYLE):
        fig, baseline, checks['baseline'] = make_baseline(root)
        baseline.to_csv(tables / 'baseline_density_and_flows.csv', index=False)
        save(fig, 'both_channels_baseline_with_companion_cuts_AN', '6', 'main',
             '1LJ 06 스타일의 반투명 stack과 단일 reference signal을 bin별 Events로 표시',
             'Nominal DD simulation with the companion selection applied. '
             'Background components are stacked; error bars show weighted-MC statistical uncertainty. '
             'Each channel has one solid red signal benchmark. The vertical axis shows expected events per native bin.',
             '가변 native bin별 수율이며 density나 unit-area normalization이 아니다. 표시 밖 flow는 CSV에 보존한다.',
             ['two_mu_baseline_1d', 'four_mu_baseline_1d', 'baseline_density_and_flows.csv'])
        fig, support_fig, support, checks['composition'] = make_composition(root)
        support.to_csv(tables / 'composition_support.csv', index=False)
        save(fig, 'both_channels_vr_composition_with_mc_support', '11', 'main',
             '성분비와 각 영역의 MC 유효 통계를 함께 표시하고 저통계 해석을 제한',
             'Several regions have very limited weighted-MC statistics. '
             'Composition fractions in hatched regions should be interpreted with caution.',
             'N_eff<5는 표시용 경고이며 분석 선택이나 공개 기준이 아니다. 성분 변화의 물리 원인을 확정하지 않는다.',
             ['two_mu_composition_support', 'four_mu_mc_support', 'four_mu_vr_composition'])
        save(support_fig, 'both_channels_composition_mc_support', '11', 'backup',
             'Composition의 총 weighted yield, MC 통계오차, N_eff를 같은 2x4 배치로 확인',
             'Weighted MC yield and statistical support in each ABCD region.',
             'N_eff는 raw event count가 아니다. MC 오차는 sqrt(sumw2)이다.',
             ['composition_support.csv'])
        fig, audit, checks['vr_data'] = make_vr_data(root)
        audit.to_csv(tables / 'vr_data_public_region_validation.csv', index=False)
        save(fig, 'both_channels_vr_data_2d_log', '12', 'main',
             '0과 소수 관측을 구분하는 log 색상 VR 2D',
             'The original plot layout is retained. Positive counts use a logarithmic color scale; white bins have zero observed events. '
             'The angular buffer and additional released bins use distinct markings.',
             '색은 events/bin이며 density가 아니다. 채널별 색상 범위가 다르다. 기존 공개 마스크와 모든 수율은 유지한다.',
             ['shared_plane_data_cells'])
        for family, slide, name in [
                ('angular', '14', 'both_channels_angular_scan_summary_common_y'),
                ('isolation', '15', 'both_channels_isolation_scan_summary_common_y')]:
            fig, audit, checks[family] = make_scan_summary(root, family)
            audit.to_csv(tables / (family + '_scan_display_audit.csv'), index=False)
            save(fig, name, slide, 'main',
                 '두 scan 장의 y축을 -0.6~3.3으로 통일하여 reference 주변 closure 양상을 비교',
                 'Compare the degree of closure near the reference boundaries using the same vertical scale. '
                 'Points show observation-only statistical errors; bands show prediction statistical uncertainty.',
                 '전체 scan에서 완벽한 closure를 주장하지 않는다. 4mu DP는 통계 정밀도가 낮다. '
                 '미공개/미정의 ratio를 보간하지 않으며 기존 tail 병합을 유지한다.',
                 checks[family]['inputs'])
        fig, nominal, checks['nominal'] = make_nominal(root)
        nominal.to_csv(tables / 'nominal_controls_and_benchmark_expectation.csv', index=False)
        save(fig, 'both_channels_nominal_controls_and_signal_yields', '16', 'main',
             '기존 nominal Data BCD와 대표 signal A 기대 수율을 같은 조건으로 비교',
             'Nominal A observations remain blinded. The four-muon raw ABCD prediction is undefined '
             'because D=0; the MC expectation is a few events with very limited statistical support. '
             'Signal yields correspond to the explicitly named benchmarks. '
             'Control errors are central Poisson intervals; the raw ABCD prediction retains its first-order statistical error.',
             'Nominal은 DD M>=150 GeV이며 상한이 없다. 150~400 GeV는 VR 범위다. '
             'Few-event MC 기대값을 Data-driven prediction으로 대체하지 않는다.',
             ['two_mu_nominal_prediction', 'four_mu_nominal_background_prediction',
              'two_mu_cases_signal_regions', 'four_mu_cases_signal_regions'])
        fig, benchmarks, checks['signal_benchmarks'] = make_signal_benchmark_table(root)
        benchmarks.to_csv(tables / 'nominal_signal_A_benchmarks.csv', index=False)
        save(fig, 'both_channels_nominal_signal_A_benchmarks', '16', 'backup',
             '부모 질량 200/500/800/1000 GeV의 채널별 대표 신호 A 수율과 MC 통계오차',
             'Representative nominal A signal yields at the stored model cross sections. '
             'Each mass uses one explicitly listed dark-photon mass and proper lifetime per channel. '
             'The same lifetime-grid column is used as for the existing 800 GeV references.',
             'Nominal DD M>=150 GeV, 상한 없음. Proper lifetime은 질량별로 다르다. '
             '두 채널의 mZd도 달라 수율 비를 순수한 효율 비교로 해석하지 않는다.',
             ['two_mu_cases_signal_regions', 'four_mu_cases_signal_regions',
              '06_4MU_signal_yield_safety_outputs/tables/normalization.csv'])
    after = {str(path): digest(path) for path in protected}
    assert before == after, 'A frozen input changed during rendering.'
    assert len(guide) == 8
    before.update(checks['signal_benchmarks']['input_sha256'])
    checks['source_preservation'] = dict(all_frozen_input_hashes_unchanged=True,
                                        input_files=len(before),
                                        original_event_data_opened=False,
                                        nominal_data_A_opened=False,
                                        notebook_modified=False,
                                        limit_and_shape_fit_modified=False)
    (destination / 'validation.json').write_text(
        json.dumps(checks, ensure_ascii=False, indent=2, default=json_value), encoding='utf-8')
    pd.DataFrame(guide).to_csv(destination / 'plot_slide_guide.csv', index=False)
    manifest = dict(root=str(root), destination=str(destination),
                    figures=guide, protected_inputs=before,
                    command=f'python -B code/render_review.py --root {root} --output {destination}',
                    formats=['PNG', 'CSV', 'JSON', 'Python'],
                    analysis_selections_changed=False)
    (destination / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('PASS: eight PNGs; frozen inputs unchanged; nominal A remains blinded.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    render(args.root, args.output)
