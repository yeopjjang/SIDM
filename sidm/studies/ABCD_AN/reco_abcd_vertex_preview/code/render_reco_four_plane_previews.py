"""Render four actual reco-only ABCD region previews without touching notebooks."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from nominal_A_vertex_plot import write_reco_region_plot


PLANES = {'DD': (150., None), 'PP': (150., 800.),
          'PD': (150., 800.), 'DP': (150., 400.)}


def validate_tables(points, events):
    for frame in (points, events):
        if 'plane' not in frame or not frame.plane.isin(PLANES).all():
            raise ValueError('Explicit DD/PP/PD/DP plane column is required.')
    if not events.event_uid.is_unique:
        raise ValueError('Each physical extraction event needs one plane and event row.')
    for plane, (low, high) in PLANES.items():
        selected = events.loc[events.plane.eq(plane)]
        if not selected.mass.ge(low).all() or (high is not None and not selected.mass.lt(high).all()):
            raise ValueError('Wrong MJJ window for plane '+plane)
        if not (selected.mu_iso.ge(0)&selected.egm_iso.ge(0)&selected.egm_iso.lt(.5)).all():
            raise ValueError('Common isolation cuts are not satisfied.')
        mu_d = selected.mu_pixhits.le(2.)
        egm_d = selected.egm_losthits.ge(1.)
        expected = pd.Series(np.where(mu_d, 'D', 'P'), index=selected.index) + np.where(egm_d, 'D', 'P')
        if not expected.eq(plane).all():
            raise ValueError('Displacement classification disagrees with '+plane)
        expected_region = np.select(
            [selected.mu_iso.lt(.30)&selected.abs_dphi.ge(2.6),
             selected.mu_iso.ge(.30)&selected.abs_dphi.ge(2.6),
             selected.mu_iso.lt(.30)&selected.abs_dphi.lt(2.4),
             selected.mu_iso.ge(.30)&selected.abs_dphi.lt(2.4)],
            ['A','B','C','D'], default='buffer')
        if not selected.region.astype(str).str.upper().eq(pd.Series(expected_region,index=selected.index).str.upper()).all():
            raise ValueError('ABCD region assignment disagrees with current boundaries.')
    for plane in PLANES:
        p = points.loc[points.plane.eq(plane)]
        e = events.loc[events.plane.eq(plane)]
        if not p.event_uid.isin(e.event_uid).all():
            raise ValueError('Point plane does not match its event plane.')


def render(points_csv, events_csv, metadata_json, output_dir, *, zoom_limits_m=(1.30,1.30)):
    points_csv, events_csv, metadata_json = map(Path, (points_csv,events_csv,metadata_json))
    points, events = pd.read_csv(points_csv), pd.read_csv(events_csv)
    validate_tables(points, events)
    if not len(points):
        raise ValueError('No actual vertex points are available; do not substitute a synthetic plot.')
    source = json.loads(metadata_json.read_text())
    files = source.get('files', [])
    failures = source.get('failures', [])
    samples = {record['sample'] for record in files if record.get('sample')}
    full_events = source.get('display_reference_only', {}).get('full_MC_processed_events')
    fraction = (f' / {full_events:,} ({100*source.get("events_read",0)/full_events:.3f}%)'
                if full_events else '')
    coverage = (f'MC subsample: {source.get("events_read",0):,}'+fraction+' input events; '
                f'{len(files)} successful files / {len(failures)} failed file(s); '
                f'{len(samples)} samples; derived inclusive baseline')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    audits = {}
    for plane,(low,high) in PLANES.items():
        nominal = plane=='DD'
        label = plane+' MC subsample'
        mass = r'$M_{JJ}\geq150$ GeV' if high is None else rf'$150\leq M_{{JJ}}<{int(high)}$ GeV'
        metadata = dict(title=label+' — reconstructed muon-pair vertices',
                        baseline_validated=False,preview=True,synthetic=False,
                        selection_text=(f'{plane}, '+mass+r', $0\leq I_{\rm EGM}<0.5$; '
                                        r'ABCD: $I_\mu=0.30$, $\phi_H=2.6$, $\phi_L=2.4$'),
                        coverage_text=coverage,position_unit='cm',show_event_weights=False)
        filename=('nominal_' if nominal else 'vr_')+plane+'_reco_vertices_preview.png'
        audits[plane]=write_reco_region_plot(points.loc[points.plane.eq(plane)],
                    output_dir/filename,events.loc[events.plane.eq(plane)],metadata,
                    position_unit='cm',zoom_limits_m=zoom_limits_m)
    report=dict(input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (points_csv,events_csv,metadata_json)},
                common_zoom_limits_m=list(zoom_limits_m),plane_audits=audits,
                original_data_A_accessed=False,genpart_accessed=source.get('genpart_accessed'),
                baseline_validated=False,preview=True)
    (output_dir/'plot_validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('points_csv',type=Path)
    parser.add_argument('events_csv',type=Path)
    parser.add_argument('metadata_json',type=Path)
    parser.add_argument('output_dir',type=Path)
    args=parser.parse_args()
    result=render(args.points_csv,args.events_csv,args.metadata_json,args.output_dir)
    print(json.dumps({plane:dict(vertices=value['displayed_vertices'],events=value['event_counts'])
                      for plane,value in result['plane_audits'].items()},indent=2,allow_nan=False))


if __name__=='__main__':
    main()
