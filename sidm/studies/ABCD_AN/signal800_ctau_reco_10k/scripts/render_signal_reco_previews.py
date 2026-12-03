"""Render exactly three signed-RZ signal figures from a balanced MC pilot."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from signal_reco_vertex_plot import write_signal_vertex_plot


DAUGHTER_MASSES=(.25,1.2,5.)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _model_frame(frame, catalog):
    """Validate every model tag against the authoritative selected catalog."""
    for field in ('sample','parent_mass_GeV','daughter_mass_GeV','ctau_mm'):
        if field not in frame:raise ValueError('Missing model field '+field)
    if not frame['sample'].isin(catalog.index).all():
        raise ValueError('Input rows contain a model outside the requested 15 samples.')
    result=frame.copy()
    for field in ('parent_mass_GeV','daughter_mass_GeV','ctau_mm'):
        expected=catalog[field].reindex(frame['sample']).to_numpy(float)
        actual=pd.to_numeric(frame[field],errors='raise').to_numpy(float)
        if not np.isclose(actual,expected,rtol=1e-12,atol=1e-15).all():
            raise ValueError('Input model parameters disagree with catalog field '+field)
        # Use the exact catalog parameter for grouping, rather than a decimal
        # CSV round-trip variant. Position coordinates are not changed.
        result[field]=expected
    return result


def render(points_csv,events_csv,metadata_json,catalog_json,output_dir,*,expected_raw_events=10000):
    paths=list(map(Path,(points_csv,events_csv,metadata_json,catalog_json)))
    points_csv,events_csv,metadata_json,catalog_json=paths
    source=json.loads(metadata_json.read_text())
    catalog_source=json.loads(catalog_json.read_text())
    catalog=pd.DataFrame(catalog_source['samples'])
    catalog=catalog.loc[catalog.parent_mass_GeV.eq(800.)
                        &catalog.daughter_mass_GeV.isin(DAUGHTER_MASSES)].set_index('sample')
    if len(catalog)!=15 or not catalog.index.is_unique:
        raise ValueError('Expected exactly 15 unique mB=800 GeV samples.')
    if not catalog.groupby('daughter_mass_GeV').ctau_mm.nunique().eq(5).all():
        raise ValueError('Every requested daughter mass requires its five stored lifetimes.')
    if _hash(catalog_json)!=source['source_catalog_sha256']:
        raise ValueError('The extraction and plot catalog SHA do not match.')
    if source.get('genpart_accessed') is not False:
        raise ValueError('This task excludes generator-coordinate processing.')
    if source.get('no_additional_DD_MJJ_ABCD_selection') is not True:
        raise ValueError('The extraction must use the requested inclusive reco selection.')
    if source.get('pilot_2000_merged') is not False or source.get('full_scan') is not False:
        raise ValueError('Use the fresh bounded pilot, not a merged or full-population result.')
    if source.get('events_successfully_processed')!=expected_raw_events:
        raise ValueError('Successful raw event count does not equal the requested pilot budget.')
    coverage=pd.DataFrame(source['model_samples']).set_index('sample')
    if set(coverage.index)!=set(catalog.index) or not coverage.index.is_unique:
        raise ValueError('Model coverage must contain precisely the requested 15 samples.')
    budgets=coverage.processed_raw_events.astype(int)
    low=expected_raw_events//15
    if budgets.sum()!=expected_raw_events or not budgets.isin([low,low+1]).all():
        raise ValueError('The pilot event budget is not balanced over the 15 models.')
    if not budgets.eq(coverage.raw_event_budget.astype(int)).all():
        raise ValueError('Not every individual model quota was met.')
    if coverage.events_with_unknown_vertex_io.astype(int).sum():
        raise ValueError('Unknown vertex I/O must be resolved before it can be labeled as absent association.')
    events=_model_frame(pd.read_csv(events_csv),catalog)
    points=_model_frame(pd.read_csv(points_csv),catalog)
    if not events.event_uid.is_unique:
        raise ValueError('Duplicate event ledger rows.')
    if 'unavailable_vertex_collections' in events:
        if events.unavailable_vertex_collections.fillna('').astype(str).str.strip().ne('').any():
            raise ValueError('Event ledger contains unknown vertex I/O.')
    if len(events)!=source['selected_events'] or len(points)!=source['fit_points']:
        raise ValueError('Table row totals disagree with extraction provenance.')
    selected_counts=events.groupby('sample').size().reindex(catalog.index,fill_value=0)
    fit_counts=points.groupby('sample').size().reindex(catalog.index,fill_value=0)
    if not selected_counts.eq(coverage.selected_events.reindex(catalog.index)).all():
        raise ValueError('A model selected-event count disagrees with extraction metadata.')
    if not fit_counts.eq(coverage.raw_fit_points.reindex(catalog.index)).all():
        raise ValueError('A model vertex count disagrees with extraction metadata.')
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    report=dict(input_sha256={str(path):_hash(path) for path in paths},
                expected_raw_events=expected_raw_events,processed_raw_events=int(budgets.sum()),
                samples=15,inclusive_reco_only=True,genpart_accessed=False,
                luminosity_normalized=False,position_unit='cm',
                coordinate_unit_producer_source=source.get('position_unit_source'),
                plot_helper_sha256=_hash(Path(__file__).with_name('signal_reco_vertex_plot.py')),
                geometry_helper_sha256=_hash(Path(__file__).with_name('nominal_A_vertex_plot.py')),
                parent_mass_GeV=800.,daughter_audits={})
    for mass in DAUGHTER_MASSES:
        models=catalog.loc[catalog.daughter_mass_GeV.eq(mass)].sort_values('ctau_mm')
        model_coverage=coverage.reindex(models.index)
        input_events_by_ctau={float(catalog.loc[name,'ctau_mm']):int(coverage.loc[name,'processed_raw_events'])
                              for name in models.index}
        raw_total=int(model_coverage.processed_raw_events.sum())
        per_model=model_coverage.processed_raw_events.astype(int)
        each=(str(per_model.iloc[0]) if per_model.nunique()==1
              else f'{per_model.min()}–{per_model.max()}')
        metadata=dict(title=(rf'MC signal — $m_B=800$ GeV, $m_{{Z_D}}={mass:g}$ GeV: '
                              'reconstructed dimuon fit positions'),
                      status_text='BALANCED 10k MC PILOT — partial MC sample',
                      selection_text='Inclusive reconstructed μ-LJ/EGM-LJ selection; no DD, MJJ or ABCD cuts',
                      coverage_text=(f'{expected_raw_events:,} input events across 15 models; '
                                     f'this daughter mass: {raw_total:,} events, five lifetimes, {each} per model'),
                      lifetimes_mm=models.ctau_mm.astype(float).tolist(),
                      input_events_by_ctau=input_events_by_ctau,
                      position_unit='cm',synthetic=False,model_label=dict(parent_mass_GeV=800.,
                                                                      daughter_mass_GeV=mass),
                      coordinate_unit_producer_source=source.get('position_unit_source'))
        p=points.loc[points.daughter_mass_GeV.eq(mass)]
        e=events.loc[events.daughter_mass_GeV.eq(mass)]
        filename='signal_mB800_mZD'+f'{mass:g}'.replace('.','p')+'_reco_vertices_10k.png'
        audit=write_signal_vertex_plot(p,output_dir/filename,e,metadata,position_unit='cm',
                    overview_limits_m=(15.,10.),zoom_limits_m=(3.1,1.3),max_points_per_lifetime=None)
        audit['png']=filename
        audit['source_model_coverage']=model_coverage.reset_index().to_dict('records')
        audit['model_parameter_columns_validated_against_catalog']=True
        report['daughter_audits'][f'{mass:g}']=audit
    if sum(a['raw_valid_vertices'] for a in report['daughter_audits'].values())!=len(points):
        raise AssertionError('Not every valid point is represented in one daughter-mass figure.')
    (output_dir/'signal_reco_10k_plot_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('points_csv',type=Path);parser.add_argument('events_csv',type=Path)
    parser.add_argument('metadata_json',type=Path);parser.add_argument('catalog_json',type=Path)
    parser.add_argument('output_dir',type=Path)
    args=parser.parse_args()
    report=render(args.points_csv,args.events_csv,args.metadata_json,args.catalog_json,args.output_dir)
    print(json.dumps({mass:dict(raw_vertices=audit['raw_valid_vertices'],shown=audit['displayed_vertices'],
                               lifetimes_mm=audit['lifetimes_mm'])
                      for mass,audit in report['daughter_audits'].items()},indent=2))


if __name__=='__main__':main()
