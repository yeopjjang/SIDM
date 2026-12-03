"""One-time guarded regeneration of 05 caches after the static helper merge.

The default mode is read-only. --execute is for the coordinating agent only
after fresh notebooks 01--04 and the actual 06 review-cache producer complete.
No cache fingerprint is changed or accepted without running its real producer.
"""
from pathlib import Path
import argparse
import ast
import copy
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
import pickle
import shutil
import sys

import numpy as np
import pandas as pd


AN = next(parent for parent in Path(__file__).resolve().parents
          if (parent/'abcd_an_common.py').is_file())
WORK = AN/'.helper_merge_work'
OUTPUT = AN/'05_LLP_update_outputs'
BACKUP = WORK/'bootstrap_05_original'
STATUS = WORK/'bootstrap_05_status.json'
PRIOR_DD = AN/'helper_consolidation_outputs/provenance/prior_public_2mu_DD_controls.json'
CACHE_NAMES = ('two_mu_data_rectangles.pkl', 'fourmu_iso_extension.pkl',
               'four_mu_nominal_controls.pkl')
IO_COLUMNS = {
    'original_data_queried', 'new_query', 'existing_05_cache_observation',
    'existing_02_observation', 'exact_existing_row_space_reuse',
    'reused_shared_rectangle', 'reused_05_cache', 'reused_06_review_cache',
    'reconstructed_exact_public_row_space', 'generation_files',
}
IDENTITY_COLUMNS = ('sample','plane','region','scope','case','point_id','scan_axis',
                    'id','channel','comparison_case','query_kind','signal_decay',
                    'generation_decay','binning','window','method','check')


def sha(path):
    path=Path(path)
    if not path.is_file() or path.is_symlink():
        raise AssertionError('Expected a regular input: '+str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    path=Path(path)
    if not path.is_file() or path.is_symlink():
        raise AssertionError('Expected a regular cache: '+str(path))
    with path.open('rb') as handle:return pickle.load(handle)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def helpers():
    if str(AN) not in sys.path:sys.path.insert(0,str(AN))
    import abcd_an_common as common
    return common


def two_expected(common):
    source=AN/'02_2MU2E_AN_extended_MJJ_outputs'
    prior=pd.read_csv(source/'tables/full_data_input_manifest.csv').sort_values('path')
    records=[dict(source='Notebook05 direct-gated controls/VR',path=row['path'],
                  size_bytes=int(row['size_bytes']),sha256=row['sha256']) for row in prior.to_dict('records')]
    assert len(records)==68
    names={'_read_new_data','_rectangles','_key'}
    tree=common._an_logical_tree('abcd_llp_2mu2e')
    selected=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert {n.name for n in selected}==names
    code=[ast.dump(node,include_attributes=False) for node in selected]
    fingerprint=digest(dict(data=records,code=code,common=sha(common.__file__),
                            guard=sha(common.abcd_an_extended_data.__file__)))
    metadata=json.loads((source/'manifest.json').read_text())['metadata']['mc']
    return fingerprint,records,metadata['source_fingerprint']


def four_expected(common):
    source=AN/'03_4MU_AN_outputs'
    shared=load(source/'cache/vr_data_4mu.pkl')
    review=load(AN/'06_4MU_signal_yield_safety_outputs/cache/iso03_review_VR_counts.pkl')
    mc=json.loads((source/'manifest.json').read_text())['metadata']['source_fingerprint']
    config=json.loads((AN.parent/'ABCD_finalize/04_4mu_VR2_summary_outputs/manifest.json').read_text())['settings']
    reader=dict(version=1,data=review['input_DATA_records'],MC=mc,
                histogram=config['current_hist'],common=sha(common.__file__),
                reader=common.abcd_an_4mu_mass._primary_reader_signature())
    shared_fingerprint=digest(reader)
    if shared['fingerprint']!=shared_fingerprint:
        raise AssertionError('Run fresh03/shared VR cache before05 bootstrap.')
    if review['MC_fingerprint']!=mc:
        raise AssertionError('Run the real06 review-cache producer for the fresh03 MC first.')
    return digest(dict(reader=reader,version=2)),shared_fingerprint


def nominal_expected(common):
    nominal=common.abcd_llp_nominal_4mu
    config,records,_,mc=nominal._scope_configuration(AN)
    _,_,gates=nominal._gate_evidence(AN,mc)
    reader=nominal._reader_fingerprint()
    fingerprint=nominal._digest_object(dict(version=1,spec=nominal.SPEC,
        authorization=nominal.AUTHORIZATION,
        config={key:config[key] for key in ('topology','current_hist','expected_current_channel',
                                          'partner_iso_low','partner_iso_high')},
        input_DATA_records=records,MC_fingerprint=mc,gate_fingerprints=gates,
        reader_fingerprint=reader,queries=nominal._query_records()))
    return fingerprint,reader,records,mc


def stale_two(saved, expected):
    fingerprint,records,mc=expected
    return saved.get('fingerprint')!=fingerprint or saved.get('input_records')!=records or saved.get('source_MC_fingerprint',mc)!=mc


def stale_four(saved, expected):
    fingerprint,reader=expected
    return saved.get('fingerprint')!=fingerprint or saved.get('reader_fingerprint')!=reader


def stale_nominal(saved,expected):
    fingerprint,reader,records,mc=expected
    return (saved.get('fingerprint')!=fingerprint or saved.get('reader_fingerprint')!=reader
            or saved.get('input_DATA_records')!=records or saved.get('MC_fingerprint')!=mc)


def compare_counts(before,after,label):
    a,b=before['counts'],after['counts']
    if set(a)!=set(b):
        raise AssertionError((label,'Query-set changed',len(a),len(b),
                              sorted(set(a)-set(b)),sorted(set(b)-set(a))))
    if a!=b:
        raise AssertionError((label,'Existing exact counts changed',
                              [(key,a[key],b[key]) for key in a if a[key]!=b[key]][:8]))
    return dict(cache=label,queries=len(a),query_set_identical=True,all_counts_exact=True)


def original_query_whitelists(originals):
    """Use only original05 requests that have both a gate audit and an exact count."""
    result={}
    for channel,filename,table,fields in (
        ('two_mu',CACHE_NAMES[0],'two_mu_data_query_audit',('xlow','xhigh','ylow','yhigh')),
        ('four_mu',CACHE_NAMES[1],'four_mu_data_query_audit',
         ('physical_xlow','physical_xhigh','physical_ylow','physical_yhigh'))):
        frame=pd.read_csv(OUTPUT/'tables'/(table+'.csv'),float_precision='round_trip')
        if not frame.mc_gate_pass.eq(True).all():raise AssertionError(('Old query gate failed',channel))
        counts=originals[filename]['counts'];keys=[]
        for row in frame.to_dict('records'):
            key=(str(row['plane']),float(row['mass_low']),float(row['mass_high']),
                 *(float(row[field]) for field in fields))
            if key not in counts or counts[key]!=row['count']:
                raise AssertionError(('Old query audit/count mismatch',channel,key))
            keys.append(key)
        if len(keys)!=len(set(keys)) or set(keys)!=set(counts):
            raise AssertionError(('Original05 full query set is not unique/exact',channel))
        result[channel]=frozenset(keys)
    return result


@contextmanager
def bounded_readers(common,allowed,audit):
    """Reject a novel raw query before reaching either original guarded reader."""
    two=common.abcd_llp_2mu2e
    mass=common.abcd_an_4mu_mass
    original_two,original_four=two._read_new_data,mass._read_primary_rectangles
    def check(channel,pending):
        keys=set(pending)
        if not keys<=allowed[channel]:
            raise AssertionError(('Raw query outside original05 approved full set',
                                  channel,sorted(keys-allowed[channel])))
        for key in keys:
            high=({'PP':800.,'PD':800.,'DP':400.}.get(key[0])
                  if channel=='two_mu' else 400. if key[0] in ('PP','PD','DP') else None)
            if key[0] not in ('PP','PD','DP') or key[1:3]!=(150.,high):
                raise AssertionError(('New raw query outside the approved VR scope',channel,key))
        audit.append(dict(channel=channel,pending_queries=len(keys),
            old05_approved_queries=len(allowed[channel]),pre_read_subset_verified=True,
            pending_query_sha256=digest(sorted(keys)),
            original05_whitelist_sha256=digest(sorted(allowed[channel])),new_DD_queries=0))
    def read_two(config,paths,pending):
        check('two_mu',pending)
        return original_two(config,paths,pending)
    def read_four(config,paths,pending):
        check('four_mu',pending)
        return original_four(config,paths,pending)
    two._read_new_data=read_two
    mass._read_primary_rectangles=read_four
    try:
        # Namespace rebinding must reach the actual globals used by each caller.
        if two._resolve_data.__globals__[two._bindings['_read_new_data']] is not read_two:
            raise AssertionError('Two-mu direct global reader was not intercepted.')
        if mass._read_primary_rectangles is not read_four:
            raise AssertionError('Four-mu namespace reader was not intercepted.')
        yield
    finally:
        two._read_new_data=original_two
        mass._read_primary_rectangles=original_four


@contextmanager
def prior_public_dd_inputs(common,originals,state):
    """Reuse six published05 controls as observations, never as newly queried DD."""
    from threadpoolctl import threadpool_limits
    two=common.abcd_llp_2mu2e
    original=two._resolve_data
    saved=originals[CACHE_NAMES[0]]
    if saved['count_fingerprint']!=two._count_fingerprint(saved['counts']):
        raise AssertionError('Original05 count checksum differs.')
    _,current_records,_=two_expected(common)
    if saved['input_records']!=current_records:
        raise AssertionError('Prior public DD controls require the exact same68 Data records.')
    actual_records=[common.candidate_input_record(Path(row['path']),row['source']) for row in current_records]
    if actual_records!=current_records:
        raise AssertionError('Prior-public DD input Data path/size/SHA differ from actual files.')
    audit_frame=pd.read_csv(OUTPUT/'tables/two_mu_data_query_audit.csv',float_precision='round_trip')
    expected={('DD',150.,np.inf,*bounds) for edge in (2.,5.) for bounds in
              ((edge,np.inf,2.6,np.inf),(0.,edge,-np.inf,2.4),(edge,np.inf,-np.inf,2.4))}
    def resolve(mc,requests,known,source,output_dir,**kwargs):
        resolved=dict(known)
        with threadpool_limits(limits=1,user_api='blas'):
            two._reuse_linear_queries(mc,requests,resolved)
        missing={key for key in requests if key not in resolved and key[0]=='DD'}
        if missing!=expected:raise AssertionError(('Unexpected missing published DD controls',sorted(missing)))
        models=sorted(mc['signals'][('DD','nominal')])
        matching=np.array([model.startswith('2Mu2E_') for model in models])
        if len(models)!=120 or matching.sum()!=60:raise AssertionError('Retain all120 hypotheses.')
        rows=[];supplement=dict(known)
        for key in sorted(missing):
            request=requests[key]
            if request['region'] not in 'BCD' or not request.get('gate_pass'):
                raise AssertionError(('Prior observation is not an approved control',key))
            _,_,_,xl,xh,yl,yh=key
            for iso,phi in ((.3,2.6),(.2,2.7)):
                if min(xh,iso)>max(xl,0.) and yh>max(yl,phi):
                    raise AssertionError(('Prior control overlaps protected nominal A',key))
            selected=audit_frame.loc[audit_frame.plane.eq('DD') & audit_frame.xlow.eq(xl)
                & audit_frame.xhigh.eq(xh) & audit_frame.ylow.eq(yl) & audit_frame.yhigh.eq(yh)]
            if len(selected)!=1:raise AssertionError(('Missing unique original05 audit',key))
            old=selected.iloc[0]
            if (old.region!=request['region'] or not old.mc_gate_pass or old.new_query
                    or not old.old_strict_pass or not old.existing_05_cache_observation
                    or old.nominal_A_evaluated or old['count']!=saved['counts'][key]):
                raise AssertionError(('Prior05 audit does not certify this scalar',key))
            regions,_,_=two._moments(mc,'DD',request['spec'],models,matching)
            policy=two._gate_policy(regions,'BCD')
            if not policy['old_strict_pass'] or not all(row['all_signal_models_valid'] for row in regions if row['region'] in 'BCD'):
                raise AssertionError(('Current all120 strict BCD gate failed',key))
            own=next(row for row in regions if row['region']==request['region'])
            rows.append(dict(query_key=key,region=request['region'],count=saved['counts'][key],
                variance=saved['counts'][key],origin='Prior publicly released05 aggregate observation',
                same68_DATA_records=True,nominal_A_overlap=False,raw_DD_queries=0,
                current_MC_background=own['background'],current_max_S_B=own['max_S_B'],
                current_signal_hypotheses=120,current_BCD_strict_pass=True))
            supplement[key]=saved['counts'][key]
        checked=dict(supplement)
        with threadpool_limits(limits=1,user_api='blas'):
            two._reuse_linear_queries(mc,requests,checked)
        if any(key[0]=='DD' for key in set(requests)-set(checked)):
            raise AssertionError('No DD query may remain before the real guarded reader.')
        proof=dict(kind='Reused prior-public scalar observations; no cache-fingerprint retagging',
            original_cache_path=str(BACKUP/'cache'/CACHE_NAMES[0]),
            original_cache_sha256=sha(BACKUP/'cache'/CACHE_NAMES[0]),
            original_count_fingerprint=saved['count_fingerprint'],
            original_source_MC_fingerprint=saved.get('source_MC_fingerprint'),
            original_audit_path=str(OUTPUT/'tables/two_mu_data_query_audit.csv'),
            original_audit_sha256=sha(OUTPUT/'tables/two_mu_data_query_audit.csv'),
            original05_manifest_sha256=sha(BACKUP/'manifest.json'),
            input_DATA_records=current_records,input_DATA68_path_size_SHA_verified=True,
            current_MC_fingerprint=mc['metadata']['source_fingerprint'],
            generation_script=state['generation_script'],controls=rows,
            new_DD_queries=0,new_scope_queries=0,known_input_scope='Exactly six previously published05 B/C/D scalars')
        PRIOR_DD.parent.mkdir(parents=True,exist_ok=True);write_json(PRIOR_DD,proof)
        state['prior_public_DD_input']=dict(path=str(PRIOR_DD),sha256=sha(PRIOR_DD),controls=6,
            source='Prior05 aggregate-cache and public query audit; not notebook02 observations')
        result,audit,metadata=original(mc,requests,supplement,source,output_dir,**kwargs)
        for row in audit:
            key=(row['plane'],row['mass_low'],row['mass_high'],row['xlow'],row['xhigh'],row['ylow'],row['yhigh'])
            row['prior05_public_observation']=key in missing
            if key in missing:
                row['existing_02_observation']=False
                row['existing_05_cache_observation']=True
        metadata['reused_02_rectangles']-=6
        metadata.update(prior05_public_DD_controls_reused=6,prior05_public_DD_input=state['prior_public_DD_input'],
            repeated_authorized_VR_queries=metadata['new_Data_rectangles'],new_scope_queries=0,
            prior_public_input_DATA_files_hashed=68)
        cache=OUTPUT/'cache'/CACHE_NAMES[0];fresh=load(cache)
        immutable={key:copy.deepcopy(fresh[key]) for key in ('fingerprint','reader_fingerprint','count_fingerprint','counts')}
        fresh['prior_public_observation_input']=state['prior_public_DD_input']
        fresh['generation_history'].append(dict(kind='Prior-public DD observation reuse',
            input=state['prior_public_DD_input'],controls=rows,new_DATA_queries=0,new_scope_queries=0,
            repeated_authorized_VR_queries=metadata['new_Data_rectangles'],raw_files_opened=0))
        if any(fresh[key]!=value for key,value in immutable.items()):
            raise AssertionError('Count or producer fingerprint changed during provenance annotation.')
        with cache.open('wb') as handle:pickle.dump(fresh,handle,protocol=pickle.HIGHEST_PROTOCOL)
        metadata['data_cache_generation_history']=fresh['generation_history']
        return result,audit,metadata
    two._resolve_data=resolve
    try:yield
    finally:two._resolve_data=original


def compare_tables(result,record):
    checks=[]
    for name,frame in result['tables'].items():
        path=OUTPUT/'tables'/(name+'.csv')
        if not path.is_file() or name.endswith(('_input_manifest','_inputs')):continue
        old=pd.read_csv(path,float_precision='round_trip')
        postprocessing=[]
        if name=='four_mu_nominal_data_validation' and len(old)==14 and len(frame)==10:
            # The final report adds four count-interval checks to this producer's ten.
            if old.check.duplicated().any() or frame.check.duplicated().any() or not set(frame.check)<=set(old.check):
                raise AssertionError((name,'Producer validation names differ from the final report'))
            tree=ast.parse((AN/'abcd_an_plots.py').read_text())
            for function in tree.body:
                if isinstance(function,ast.FunctionDef) and function.name in (
                        'an_llp_report__four_mu_nominal_presentation','an_llp_report__four_mu_nominal_yield_figures'):
                    for node in ast.walk(function):
                        if isinstance(node,ast.keyword) and node.arg=='check' and isinstance(node.value,ast.Constant):
                            postprocessing.append(dict(check=node.value.value,source_function=function.name,
                                source_lineno=node.value.lineno,source_path=str(AN/'abcd_an_plots.py'),
                                source_sha256=sha(AN/'abcd_an_plots.py')))
            extra=set(old.check)-set(frame.check)
            if extra!={row['check'] for row in postprocessing} or len(extra)!=4 or not old.loc[old.check.isin(extra),'passed'].all():
                raise AssertionError((name,'Four report-only checks do not match the actual source'))
            old=old.set_index('check',drop=False).loc[frame.check].reset_index(drop=True)
        if len(old)!=len(frame):raise AssertionError((name,'row count',len(old),len(frame)))
        identity=[column for column in IDENTITY_COLUMNS if column in old]
        if any(column not in frame for column in identity):
            raise AssertionError((name,'Missing semantic identity column'))
        for column in identity:
            pd.testing.assert_series_equal(old[column].fillna('').astype(str).reset_index(drop=True),
                frame[column].fillna('').astype(str).reset_index(drop=True),check_names=False,
                obj=name+'.'+column)
        columns=[column for column in old if column in frame and pd.api.types.is_numeric_dtype(old[column])
                 and pd.api.types.is_numeric_dtype(frame[column]) and column not in IO_COLUMNS]
        for column in columns:
            np.testing.assert_allclose(old[column].to_numpy(float),frame[column].to_numpy(float),
                                       rtol=1e-12,atol=1e-12,equal_nan=True,err_msg=name+'.'+column)
        checks.append(dict(table=name,rows=len(frame),numeric_columns=len(columns),numeric_unchanged=True,
                           identity_columns=identity,semantic_row_order_unchanged=True,
                           report_postprocessing_checks=postprocessing))
    record.extend(checks)


def close_figures(result):
    import matplotlib.pyplot as plt
    for _,figure in result.get('figures',[]):plt.close(figure)


def json_default(value):
    if isinstance(value,Path):return str(value)
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path,value):
    temporary=Path(path).with_suffix(Path(path).suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=json_default)+'\n')
    temporary.replace(path)


def snapshot_file(path):
    relative=Path(path).relative_to(OUTPUT)
    destination=BACKUP/relative
    if destination.exists():
        raise AssertionError('Existing bootstrap backup; inspect status before retry: '+str(destination))
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,destination)
    if sha(path)!=sha(destination):raise AssertionError('Backup mismatch: '+str(path))


def write_tables(result):
    for name,frame in result['tables'].items():
        target=OUTPUT/'tables'/(name+'.csv')
        if target.is_file() and not (BACKUP/'tables'/target.name).exists():snapshot_file(target)
        if target.is_symlink():raise AssertionError('Refuse a symlink table: '+str(target))
        target.parent.mkdir(parents=True,exist_ok=True)
        frame.to_csv(target,index=False)


def isolate_if_stale(name,stale,state):
    path=OUTPUT/'cache'/name
    if stale:
        if not (BACKUP/'cache'/name).is_file():raise AssertionError('Preserved original cache required')
        if path.exists():path.unlink()
        if name not in state['isolated_stale_caches']:state['isolated_stale_caches'].append(name)
        write_json(STATUS,state)


def input_hashes():
    paths=[AN/name/'manifest.json' for name in ('02_2MU2E_AN_extended_MJJ_outputs',
        '03_4MU_AN_outputs','04_4MU_AN_extended_MJJ_outputs')]
    paths += [AN/'03_4MU_AN_outputs/cache/vr_data_4mu.pkl',
        AN/'06_4MU_signal_yield_safety_outputs/cache/iso03_review_VR_counts.pkl',
        AN/'abcd_an_common.py',AN/'abcd_an_plots.py']
    return {str(path):sha(path) for path in paths}


def run(execute=False,resume=False):
    common=helpers()
    if resume and not execute:raise AssertionError('--resume requires explicit --execute.')
    if resume and not BACKUP.is_dir():raise AssertionError('Original preserved inputs required to resume.')
    original_root=BACKUP if BACKUP.is_dir() else OUTPUT
    originals={name:load(original_root/'cache'/name) for name in CACHE_NAMES}
    current={name:load(OUTPUT/'cache'/name) if (OUTPUT/'cache'/name).is_file() else originals[name] for name in CACHE_NAMES}
    allowed=original_query_whitelists(originals)
    expected_two=two_expected(common)
    try:expected_four=four_expected(common);four_status=stale_four(current[CACHE_NAMES[1]],expected_four)
    except AssertionError as error:
        if execute:raise
        expected_four=None;four_status=str(error)
    preflight=dict(mode='read-only preflight' if not execute else 'real producer regeneration',
        resume=resume,two_mu_stale=stale_two(current[CACHE_NAMES[0]],expected_two),four_mu_stale=four_status,
        nominal_current_reader=common.abcd_llp_nominal_4mu._reader_fingerprint(),
        nominal_saved_reader=originals[CACHE_NAMES[2]].get('reader_fingerprint'),
        nominal_query_ids=sorted(originals[CACHE_NAMES[2]]['counts']),
        original_cache_queries={name:len(saved['counts']) for name,saved in originals.items()},
        pre_read_whitelist={channel:dict(queries=len(keys),sha256=digest(sorted(keys)),
            audit_table=str(OUTPUT/'tables'/(channel+'_data_query_audit.csv')),
            audit_table_sha256=sha(OUTPUT/'tables'/(channel+'_data_query_audit.csv')))
                            for channel,keys in allowed.items()},
        generation_script=dict(path=str(Path(__file__).resolve()),
            size_bytes=Path(__file__).stat().st_size,sha256=sha(__file__)),
        helper_sha256={name:sha(AN/name) for name in ('abcd_an_common.py','abcd_an_plots.py')})
    print(json.dumps(preflight,indent=2),flush=True)
    if not execute:return
    if BACKUP.exists() and not resume:raise AssertionError('A bootstrap backup already exists; use reviewed --resume.')
    before=input_hashes()
    if not resume:
        for name in CACHE_NAMES:snapshot_file(OUTPUT/'cache'/name)
        snapshot_file(OUTPUT/'manifest.json')
    previous_state=json.loads(STATUS.read_text()) if resume and STATUS.exists() else None
    if previous_state and previous_state['input_hashes']!=before:
        raise AssertionError('A protected dependency changed after the failed attempt.')
    manifest=json.loads((BACKUP/'manifest.json').read_text())
    state=dict(started_utc=datetime.now(timezone.utc).isoformat(),status='RUNNING',
        stage='snapshot complete',bootstrap_only=True,actual_producer=True,
        helper_sha256=preflight['helper_sha256'],input_hashes=before,
        generation_script=preflight['generation_script'],pre_read_whitelist=preflight['pre_read_whitelist'],
        preserved_cache_sha256={name:sha(BACKUP/'cache'/name) for name in CACHE_NAMES},
        isolated_stale_caches=[],cache_comparisons=[],table_comparisons=[],pre_read_guards=[],
        prior_public_DD_input=current[CACHE_NAMES[0]].get('prior_public_observation_input'),
        previous_attempts=[previous_state] if previous_state else [])
    write_json(STATUS,state)
    try:
        isolate_if_stale(CACHE_NAMES[0],preflight['two_mu_stale'],state)
        state['stage']='actual make_two_mu_evidence';write_json(STATUS,state)
        with bounded_readers(common,allowed,state['pre_read_guards']):
            with prior_public_dd_inputs(common,originals,state) if preflight['two_mu_stale'] else nullcontext():
                two=common.abcd_llp_2mu2e.make_two_mu_evidence(AN,OUTPUT,allow_new_vr_queries=True)
        close_figures(two)
        state['cache_comparisons'].append(compare_counts(originals[CACHE_NAMES[0]],load(OUTPUT/'cache'/CACHE_NAMES[0]),CACHE_NAMES[0]))
        compare_tables(two,state['table_comparisons'])
        isolate_if_stale(CACHE_NAMES[1],bool(four_status),state)
        state['stage']='actual make_four_mu_evidence';write_json(STATUS,state)
        with bounded_readers(common,allowed,state['pre_read_guards']):
            four=common.abcd_llp_4mu.make_four_mu_evidence(AN,OUTPUT,allow_new_vr_queries=True)
        close_figures(four)
        state['cache_comparisons'].append(compare_counts(originals[CACHE_NAMES[1]],load(OUTPUT/'cache'/CACHE_NAMES[1]),CACHE_NAMES[1]))
        compare_tables(four,state['table_comparisons'])
        state['stage']='actual make_shared_plane_figures';write_json(STATUS,state)
        shared=common.abcd_llp_planes.make_shared_plane_figures(AN,OUTPUT)
        close_figures(shared)
        compare_tables(shared,state['table_comparisons'])
        if shared['metadata']['original_DATA_files_opened']!=0 or shared['metadata']['new_raw_DATA_queries']!=0:
            raise AssertionError('The shared-plane renderer must remain reader-free.')
        for result in (two,four,shared):
            for name,frame in result['tables'].items():
                if name.endswith('_validation') and not frame.passed.all():raise AssertionError(name)
            write_tables(result)
        producers={'two_mu_new_evidence':two['metadata'],'four_mu_new_evidence':four['metadata'],
                   'shared_planes':shared['metadata']}
        manifest['metadata'].update(producers)
        manifest['bootstrap_only']=True
        manifest['bootstrap']=dict(actual_producer=True,
            producers=['make_two_mu_evidence(allow_new_vr_queries=True)',
                       'make_four_mu_evidence(allow_new_vr_queries=True)',
                       'make_shared_plane_figures'],
            helper_sha256=state['helper_sha256'],comparison_audit=copy.deepcopy(state),
            generation_script=state['generation_script'],
            final_report_required='Run normal05 after nominal-cache producer succeeds')
        for result in (two,four,shared):manifest['tables'].update({name:len(frame) for name,frame in result['tables'].items()})
        write_json(OUTPUT/'manifest.json',manifest)
        expected_nominal=nominal_expected(common)
        nominal_current=load(OUTPUT/'cache'/CACHE_NAMES[2]) if (OUTPUT/'cache'/CACHE_NAMES[2]).is_file() else originals[CACHE_NAMES[2]]
        isolate_if_stale(CACHE_NAMES[2],stale_nominal(nominal_current,expected_nominal),state)
        state['stage']='actual make_nominal_four_mu_evidence';write_json(STATUS,state)
        nominal=common.abcd_llp_nominal_4mu.make_nominal_four_mu_evidence(AN,OUTPUT,allow_new_queries=True)
        close_figures(nominal)
        state['cache_comparisons'].append(compare_counts(originals[CACHE_NAMES[2]],load(OUTPUT/'cache'/CACHE_NAMES[2]),CACHE_NAMES[2]))
        compare_tables(nominal,state['table_comparisons'])
        if nominal['metadata']['nominal_DATA_A_evaluated'] or nominal['metadata']['nominal_DATA_A_inferred']:
            raise AssertionError('Nominal A must remain protected.')
        if nominal['metadata']['full_DATA_cube_values_accessed']:
            raise AssertionError('Nominal controls must use only guarded scalar sums.')
        for name,frame in nominal['tables'].items():
            if name.endswith('_validation') and not frame.passed.all():raise AssertionError(name)
        write_tables(nominal)
        manifest['metadata']['four_mu_nominal_data']=nominal['metadata']
        manifest['tables'].update({name:len(frame) for name,frame in nominal['tables'].items()})
        manifest['bootstrap']['producers'].append('make_nominal_four_mu_evidence(allow_new_queries=True)')
        if input_hashes()!=before:raise AssertionError('A protected source/helper changed during bootstrap.')
        state.update(status='COMPLETE',stage='ready for normal05',finished_utc=datetime.now(timezone.utc).isoformat(),
            counts_identical=True,protected_inputs_unchanged=True,nominal_A_evaluated=False,
            this_attempt_runtime_IO=dict(two_mu_DATA_files=two['metadata']['original_DATA_files_opened'],
                two_mu_VR_queries=two['metadata']['new_Data_rectangles'],
                four_mu_DATA_files=four['metadata']['original_DATA_files_opened'],
                shared_plane_DATA_files=shared['metadata']['original_DATA_files_opened'],
                nominal_DATA_files=nominal['metadata']['original_DATA_files_opened'],
                nominal_queries=nominal['metadata']['new_nominal_DATA_queries']+nominal['metadata']['public_PP_validation_queries']),
            recorded_cache_generation_IO=dict(
                two_mu=load(OUTPUT/'cache'/CACHE_NAMES[0])['generation_history'],
                nominal=load(OUTPUT/'cache'/CACHE_NAMES[2])['generation']),
            final_cache_sha256={name:sha(OUTPUT/'cache'/name) for name in CACHE_NAMES})
        manifest['bootstrap']['comparison_audit']=copy.deepcopy(state)
        write_json(OUTPUT/'manifest.json',manifest);write_json(STATUS,state)
        print(json.dumps(dict(status=state['status'],stage=state['stage'],cache_comparisons=state['cache_comparisons']),indent=2),flush=True)
    except BaseException as error:
        state.update(status='FAILED',error=repr(error),failed_utc=datetime.now(timezone.utc).isoformat())
        write_json(STATUS,state)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='Run approved real producers and update only05 caches/tables/bootstrap manifest.')
    parser.add_argument('--resume',action='store_true',help='Resume a reviewed attempt using the exact preserved original inputs.')
    arguments=parser.parse_args()
    run(arguments.execute,arguments.resume)
