"""Reproduce exactly the previously authorized 06 VR observations.

Default execution performs MC-only preflight. --generate re-reads the identical
288 VR rectangles and writes a candidate under .helper_merge_work only. It never
installs or changes the canonical 06 cache. No nominal DD/A query is allowed.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import hashlib
import json
import pickle
import sys

sys.dont_write_bytecode = True
AN = next(parent for parent in Path(__file__).resolve().parents
          if (parent/'abcd_an_common.py').is_file())
WORK = AN / '.helper_merge_work'
sys.path[:0] = [str(AN), str(AN.parents[2])]
import numpy as np
import coffea.util
import abcd_an_common as core


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def record(path, source):
    return dict(source=source, path=str(path), size_bytes=path.stat().st_size, sha256=sha(path))


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def protected_snapshot():
    paths = set()
    for prefix in ('01','02','03','04','05'):
        paths.update(AN.glob(prefix+'*.ipynb'))
        for folder in AN.glob(prefix+'*_outputs'):
            paths.update(path for path in folder.rglob('*')
                         if path.is_file() and '.ipynb_checkpoints' not in path.parts)
    paths.update(AN/name for name in ('abcd_an_common.py','abcd_an_plots.py'))
    return {str(path):sha(path) for path in sorted(paths)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-cache', type=Path, default=AN/'06_4MU_signal_yield_safety_outputs/cache/iso03_review_VR_counts.pkl')
    parser.add_argument('--output-dir', type=Path, default=WORK/'recovery06_candidate')
    parser.add_argument('--generate', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(WORK.resolve()):
        raise ValueError('Candidate output must remain under .helper_merge_work.')
    old_path = args.baseline_cache.resolve()
    if old_path.is_symlink():
        raise ValueError('The previous approved cache must be a regular file.')
    old_record = record(old_path, 'Previous approved observation cache before regeneration')
    old = pickle.loads(old_path.read_bytes())
    native_path = AN/'03_4MU_AN_outputs/cache/native_4mu.pkl'
    native_record = record(native_path, 'Current actual native MC projection cache')
    saved = pickle.loads(native_path.read_bytes())
    inputs = saved['inputs']
    mc_fingerprint = inputs['metadata']['source_fingerprint']
    assert saved['fingerprint'] == mc_fingerprint
    base = core._an_module('abcd_an_4mu')
    mass = core._an_module('abcd_an_4mu_mass')
    safety = core._an_module('abcd_signal_yield_safety')
    points = copy.deepcopy(old['points'])
    assert len(points)==75 and sum(p['scan_family']=='angular' for p in points)==42
    assert sum(p['scan_family']=='isolation' for p in points)==33
    assert old['spec']==dict(a_iso=.3,b_iso=.3,a_phi=2.,c_phi=2.)
    assert len(old['counts'])==288
    assert old['policy']['nominal_DD_forbidden'] and old['policy']['signal_hypotheses']==120
    assert old['count_fingerprint']==json_digest([(k,old['counts'][k]) for k in sorted(old['counts'])])
    allowed_states = ('PP','PD','DP')
    phi_values=(.5,1.,1.5,2.,2.2,2.4,2.6,2.7,2.8,2.9,3.,3.05,3.1,np.pi)
    iso_values=(.05,.1,.15,.2,.25,.3,.4,.5,.75,1.,2.)
    planes = {state:base._window_planes(inputs,state,150.,400.) for state in allowed_states}
    queries, gates = {},[]
    old_gates = {(r['point_id'],r['region']):r for r in old['region_gates']}
    metrics = ['background','var_background','signal_max','var_signal_max','max_S_B']
    tokens = set()
    for point in points:
        state, value, family = point['plane'],float(point['scan_value']),point['scan_family']
        assert state in allowed_states and (point['mass_low'],point['mass_high'])==(150.,400.)
        token=(family,state,value)
        assert token not in tokens
        tokens.add(token)
        if family=='angular':
            assert value in phi_values
            spec=dict(a_iso=.3,b_iso=.3,a_phi=value,c_phi=value)
        else:
            assert family=='isolation' and value in iso_values
            spec=dict(a_iso=value,b_iso=value,a_phi=2.,c_phi=2.)
        assert {k:point[k] for k in spec}==spec
        identity={k:point[k] for k in ('point_id','scan_family','scan_axis','scan_value','plane','mass_low','mass_high')}
        regions,individual,_=base._evaluate(*planes[state],spec,dict(identity,**spec),keep_models=True)
        old_pass,new_pass=True,True
        rescued=[]
        for region in regions:
            name=region['region']
            models=[r for r in individual if r['region']==name]
            assert len(models)==120 and len({r['sample'] for r in models})==120
            moments=np.array([[r['S'],r['var_S']] for r in models])
            assert np.isfinite(moments).all() and (moments>=0).all()
            absolute=bool(region['signal_max']<1.)
            relative=bool(region['valid_background'] and region['max_S_B']<.1)
            allowed=absolute or relative
            old_pass &= relative
            new_pass &= allowed
            if absolute and not relative:rescued.append(name)
            old_region=old_gates[(point['point_id'],name)]
            np.testing.assert_allclose([region[k] for k in metrics],[old_region[k] for k in metrics],
                                       rtol=1e-10,atol=1e-12,equal_nan=True)
            assert old_region['worst_sample']==region['worst_sample']
            assert bool(old_region['new_region_pass'])==allowed
            region.update(absolute_pass=absolute,relative_pass=relative,old_region_pass=relative,
                new_region_pass=allowed,all120_signal_valid=True,finite_background_moments=bool(
                    np.isfinite([region['background'],region['var_background']]).all()))
            gates.append(region)
            assert allowed
            bounds=mass.public_data._bounds(spec,name)
            query=dict(plane=state,mass_low=150.,mass_high=400.,mc_gate_pass=True,
                query_kind='Repeat exactly the previous 06 regionwise-OR VR rectangle',region=name,
                **dict(zip(('physical_xlow','physical_xhigh','physical_ylow','physical_yhigh'),bounds)))
            key=mass._primary_key(query)
            assert key==point['_query_keys'][name] and key in old['counts']
            if key not in queries:
                queries[key]=dict(query,query_key=key,point_ids=[],**{k:region[k] for k in metrics},
                    worst_sample=region['worst_sample'],signal_hypotheses=120,all120_signal_valid=True,
                    relative_pass=relative,absolute_pass=absolute,new_region_pass=allowed)
            queries[key]['point_ids'].append(point['point_id'])
        assert old_pass==point['old_strict_pass'] and new_pass==point['new_OR_pass']
        assert bool(new_pass and not old_pass)==point['rescued_by_signal_lt1']
        assert rescued==point['rescued_regions']
    assert len(queries)==288 and set(queries)==set(old['counts'])
    assert tokens==({('angular',state,value) for state in allowed_states for value in phi_values}
                    | {('isolation',state,value) for state in allowed_states for value in iso_values})
    old_manifest_keys={tuple(r['query_key']) for r in old['query_manifest']}
    assert old_manifest_keys==set(queries)
    for key in queries:
        assert key[0] in allowed_states and key[1:3]==(150.,400.)
    reader_fingerprint=mass._primary_reader_signature()
    print('MC_PREFLIGHT_PASS: exact75 points /288 rectangles /300 region gates /36000 individual models; no nominal DD/A',flush=True)
    print('OLD_MC_FINGERPRINT',old['MC_fingerprint'],'CURRENT_MC_FINGERPRINT',mc_fingerprint,flush=True)
    print('OLD_READER',old['reader_fingerprint'],'CURRENT_READER',reader_fingerprint,flush=True)
    if not args.generate:
        assert native_record==record(native_path,native_record['source'])
        assert old_record==record(old_path,old_record['source'])
        print('PREFLIGHT_ONLY: no original Data files opened and no cache written',flush=True)
        return
    candidate=output/'cache/iso03_review_VR_counts.pkl'
    if candidate.exists():raise FileExistsError(candidate)
    current04=json.loads((AN/'04_4MU_AN_extended_MJJ_outputs/manifest.json').read_text())
    assert current04['metadata']['source_fingerprint']==mc_fingerprint
    data_records=old['input_DATA_records']
    assert len(data_records)==68 and len({r['path'] for r in data_records})==68
    paths=[Path(row['path']) for row in data_records]
    assert paths==sorted(Path(inputs['config']['data_dir']).glob('*.coffea'))
    for path,row in zip(paths,data_records):
        assert not path.is_symlink() and record(path,row['source'])==row
    before=protected_snapshot()
    allowed_paths={path.resolve() for path in paths}
    opened=[]
    original_load=coffea.util.load
    def exact_data_load(path,*positional,**keyword):
        if Path(path).resolve() not in allowed_paths:raise AssertionError('Only the exact68 original Data files may be read.')
        opened.append(str(Path(path)))
        return original_load(path,*positional,**keyword)
    coffea.util.load=exact_data_load
    try:counts,slices=mass._read_primary_rectangles(inputs['config'],paths,queries)
    finally:coffea.util.load=original_load
    assert len(opened)==len(set(opened))==68
    assert set(counts)==set(old['counts']) and counts==old['counts']
    assert slices==68*288
    for path,row in zip(paths,data_records):assert record(path,row['source'])==row
    assert before==protected_snapshot()
    sources=[native_record]+[record(AN/name,'Actual source for exact06 review-cache regeneration') for name in (
        'abcd_an_common.py','abcd_an_plots.py','04_4MU_AN_extended_MJJ_outputs/manifest.json',
        '03_4MU_AN_outputs/cache/vr_data_4mu.pkl')]
    for point in points:point['original_data_queried_in_generation']=True
    for query in queries.values():
        query.update(provenance='Fresh repeat of the identical previously authorized rectangle; count exactly reproduced',
                     original_data_queried_in_generation=True)
    generation=dict(new_DATA_queries=0,repeated_authorized_DATA_queries=288,raw_files_opened=68,
        original_data_slices_checked=slices,source_records=data_records,
        original_DATA_hashes_unchanged=True,source_01_05_unchanged=True,
        previous_counts_exactly_reproduced=True,new_scope=False,new_public_linear_functionals=0,
        previous_cache=old_record,generated_utc=datetime.now(timezone.utc).isoformat(),
        recovery_script=record(Path(__file__),'Exact-scope cache regeneration script'))
    fresh=copy.deepcopy(old)
    fresh.update(MC_fingerprint=mc_fingerprint,source_MC_fingerprint=mc_fingerprint,
        reader_fingerprint=reader_fingerprint,counts=counts,points=points,region_gates=gates,
        query_manifest=list(queries.values()),input_DATA_records=data_records,source_records=sources,
        generation=generation,protected_snapshot=before)
    fresh['count_fingerprint']=json_digest([(k,counts[k]) for k in sorted(counts)])
    assert fresh['count_fingerprint']==old['count_fingerprint']
    fresh['fingerprint']=json_digest(dict(cache_version=fresh['cache_version'],policy=fresh['policy'],
        MC_fingerprint=mc_fingerprint,reader_fingerprint=reader_fingerprint,input_DATA_records=data_records,
        source_records=sources,query_keys=sorted(counts)))
    fresh['metadata'].update(original_DATA_files_opened=0,original_MC_files_opened=0,
        current_io_context='Candidate cache consumption; fresh repeated I/O is recorded in generation',
        generation_original_DATA_files_opened=68,generation_new_raw_querycount=0,
        generation_repeated_raw_querycount=288,all_query_guards_passed=True,
        source_01_05_unchanged=True,original_DATA_hashes_unchanged=True,
        exact_previous_counts_reproduced=True,no_DD_queries=True,nominal_DD_DATA_evaluated=False,
        protected_file_count=len(before),protected_bytes=sum(Path(p).stat().st_size for p in before),
        new_public_linear_functionals=0)
    candidate.parent.mkdir(parents=True,exist_ok=True)
    candidate.write_bytes(pickle.dumps(fresh,protocol=pickle.HIGHEST_PROTOCOL))
    _,_,validation=safety._review_scan_evidence(inputs,AN,output,[])
    assert validation['all_points_VR_OR_passed']
    (output/'regeneration_manifest.json').write_text(json.dumps(dict(
        candidate=record(candidate,'Validated candidate; not installed'),generation=generation,
        validation=validation,canonical_cache_modified=False),indent=2,default=str)+'\n')
    print('CANDIDATE_VERIFIED',candidate,'COUNTS_EXACT',len(counts),'CANONICAL_CACHE_UNCHANGED',flush=True)


if __name__=='__main__':main()
