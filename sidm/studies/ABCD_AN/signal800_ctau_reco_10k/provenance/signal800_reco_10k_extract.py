"""Reco-only signal-lifetime spatial comparison; no DD, MJJ, or ABCD selection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import argparse
import contextlib
import hashlib
import json
import re
import sys
import time
import traceback
import warnings

import awkward as ak
import numpy as np
import pandas as pd
import uproot
import yaml

sys.path.insert(0,'/tmp')
from nominal_reco_abcd_extract import RecoPreviewProcessor, VERTICES
from coffea.nanoevents import NanoEventsFactory
from sidm.tools.llpnanoaodschema import LLPNanoAODSchema
import sidm.tools.sidm_processor as sp

SIDM=Path('/home/cms-jovyan/workspace/CMS-SIDM-PR/sidm')
META=SIDM/'studies/ABCD_plane_summary/ABCD_6D_inclusive_eHEM_skimv1_v1_signal_merged_samples_v1'
CHANNEL='reco_inclusive_1muLj_1egmLj_abcd_preview'
SELECTION='/tmp/nominal_reco_inclusive_control_preview.yaml'
EVENT_FIELDS=['event_uid','sample','ctau_mm','daughter_mass_GeV','parent_mass_GeV',
              'source_file','entry','event_weight','valid_fit_count','unavailable_vertex_collections',
              'mu_iso','egm_iso','mass','abs_dphi','mu_pixhits','egm_losthits','plane','abcd_region']
POINT_FIELDS=['event_uid','sample','ctau_mm','daughter_mass_GeV','parent_mass_GeV',
              'x','y','z','fit_valid','fit_collection','idx1','idx2','idx1_is_dsa','idx2_is_dsa',
              'normChi2','pair_id','source_file','entry']


def model_numbers(sample):
    m=re.fullmatch(r'2Mu2E_(\d+)GeV_([\dp]+)GeV_([\dp]+)mm',sample)
    if not m:raise ValueError(sample)
    return int(m[1]),float(m[2].replace('p','.')),float(m[3].replace('p','.'))


def number_key(value):
    if not np.isfinite(value) or value<0 or value!=np.floor(value):return None
    return int(value)


def direct_vertex_rows(path,collection,entries,fields):
    if not entries:return []
    low,high=min(entries),max(entries)+1
    with uproot.open(path,timeout=30) as f:
        arrays=f['Events'].arrays([f'{collection}_{name}' for name in fields],entry_start=low,entry_stop=high,library='ak',how=dict)
    local=np.asarray(entries,dtype=np.int64)-low
    return ak.to_list(ak.zip({name:arrays[f'{collection}_{name}'][local] for name in fields}))


def extract_signal_file(path,sample,entry_cap,logfile):
    start=time.monotonic();parent,daughter,ctau=model_numbers(sample)
    with uproot.open(path,timeout=30) as f:total=f['Events'].num_entries
    stop=total if entry_cap is None else min(total,entry_cap)
    access=[]
    events=NanoEventsFactory.from_root({path:'Events'},entry_start=0,entry_stop=stop,
        schemaclass=LLPNanoAODSchema,mode='virtual',access_log=access,
        metadata={'dataset':sample,'is_data':False,'year':'2018','skim_factor':1.,
                  'entrystart':0,'entrystop':stop},uproot_options={'timeout':30}).events()
    processor=RecoPreviewProcessor(CHANNEL,SELECTION)
    processor.obj_defs['event_identity']=lambda e:ak.zip({'entry':np.arange(len(e),dtype=np.int64)})
    with Path(logfile).open('w') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        processor.process(events)
    obj=processor.capture.objs
    if obj is None:raise RuntimeError('Processor did not reach the capture sink')
    identities=ak.to_list(obj['event_identity']) if len(obj['evt_weights']) else []
    muon_role=obj['mu_ljs'][:,0];egm_role=obj['egm_ljs'][:,0]
    observations={name:ak.to_numpy(value) for name,value in dict(
        mu_iso=muon_role.isolation,egm_iso=egm_role.isolation,mass=(muon_role+egm_role).mass,
        abs_dphi=abs(muon_role.delta_phi(egm_role)),
        mu_pixhits=ak.fill_none(ak.max(muon_role.muons.trkNumPixelHits,axis=-1),np.nan),
        egm_losthits=ak.fill_none(ak.min(egm_role.egamma.lostHits,axis=-1),np.nan)).items()}
    raw_entries=[int(x['entry']) for x in identities]
    vertex_values={};collection_errors={};vertex_read_methods={};vertex_retry_errors={}
    required=[]
    mu=obj['mu_ljs'][:,0]
    for index in range(len(identities)):
        pf=int(ak.num(mu.pfMuons,axis=-1)[index]);dsa=int(ak.num(mu.dsaMuons,axis=-1)[index]);names=[]
        if pf>=2:names.append('PatMuonVertex')
        if dsa>=2:names.append('DSAMuonVertex')
        if pf>=1 and dsa>=1:names.append('PatDSAMuonVertex')
        required.append(set(names))
    fields=['isValid','vx','vy','vz','originalMuonIdx1','originalMuonIdx2',
            'isDSAMuon1','isDSAMuon2','normChi2']
    for name in VERTICES:
        if not identities:
            vertex_values[name]=[]
        elif not any(name in item for item in required):
            vertex_values[name]=[[] for _ in identities]
        elif name not in events.fields:
            collection_errors[name]='collection absent'
        else:
            try:
                vertex_values[name]=direct_vertex_rows(path,name,raw_entries,fields)
                vertex_read_methods[name]='direct_uproot'
            except Exception as direct_error:
                try:
                    vertex_values[name]=ak.to_list(events[name][fields][raw_entries])
                    vertex_read_methods[name]='NanoEvents_retry_after_direct_error'
                    vertex_retry_errors[name]=repr(direct_error)
                except Exception as nano_error:
                    collection_errors[name]={'direct_uproot':repr(direct_error),'NanoEvents_retry':repr(nano_error)}
    counters=dict(baseline_events=len(identities),invalid_constituent_event=0,
        ambiguous_constituent_event=0,invalid_vertex_endpoint=0,unmatched_fit=0,
        invalid_fit=0,nonfinite_xyz=0,same_endpoint_fit=0,events_with_fit=0,
        events_without_associated_stored_fit=0,events_with_unavailable_vertex_collections=0)
    rows=[];points=[]
    for index,identity in enumerate(identities):
        entry=int(identity['entry']);uid=f'{sample}:{path}:{entry}'
        unavailable=set(collection_errors)&required[index]
        event=dict(event_uid=uid,sample=sample,ctau_mm=ctau,daughter_mass_GeV=daughter,
            parent_mass_GeV=parent,source_file=path,entry=entry,event_weight=float(obj['evt_weights'][index]),
            valid_fit_count=0,unavailable_vertex_collections=';'.join(sorted(unavailable)))
        rows.append(event)
        event.update({name:float(value[index]) for name,value in observations.items()})
        event['plane']=(('D' if event['mu_pixhits']<=2 else 'P')+('D' if event['egm_losthits']>=1 else 'P')) if np.isfinite([event['mu_pixhits'],event['egm_losthits']]).all() else 'invalid'
        event['abcd_region']=(('A' if event['mu_iso']<.3 else 'B') if event['abs_dphi']>=2.6 else (('C' if event['mu_iso']<.3 else 'D') if event['abs_dphi']<2.4 else 'buffer')) if np.isfinite([event['mu_iso'],event['abs_dphi']]).all() else 'invalid'
        if unavailable:counters['events_with_unavailable_vertex_collections']+=1
        keys=[];bad=False
        for dsa,role in [(False,'pfMuons'),(True,'dsaMuons')]:
            for value in ak.to_list(obj['mu_ljs'][:,0][role].idx[index]):
                key=number_key(value)
                if key is None:bad=True
                else:keys.append((dsa,key))
        if bad:
            counters['invalid_constituent_event']+=1;continue
        if len(keys)!=len(set(keys)):
            counters['ambiguous_constituent_event']+=1;continue
        keyset=set(keys)
        rawkeys={False:set(i for v in ak.to_list(events.Muon.idx[entry]) if (i:=number_key(v)) is not None),
                 True:set(i for v in ak.to_list(events.DSAMuon.idx[entry]) if (i:=number_key(v)) is not None)}
        if not all(i in rawkeys[dsa] for dsa,i in keys):raise AssertionError('Constituent idx no longer matches raw collection')
        for collection,values in vertex_values.items():
            if collection not in required[index]:continue
            for pair_index,fit in enumerate(values[index]):
                endpoint1,endpoint2=number_key(fit['originalMuonIdx1']),number_key(fit['originalMuonIdx2'])
                flags=[fit['isDSAMuon1'],fit['isDSAMuon2']]
                if endpoint1 is None or endpoint2 is None or any(flag not in [0,1] for flag in flags):
                    counters['invalid_vertex_endpoint']+=1;continue
                key1=(bool(flags[0]),endpoint1);key2=(bool(flags[1]),endpoint2)
                if key1==key2:counters['same_endpoint_fit']+=1;continue
                if key1 not in keyset or key2 not in keyset:counters['unmatched_fit']+=1;continue
                if fit['isValid']!=1:counters['invalid_fit']+=1;continue
                if not np.isfinite([fit['vx'],fit['vy'],fit['vz']]).all():
                    counters['nonfinite_xyz']+=1;continue
                points.append(dict(event_uid=uid,sample=sample,ctau_mm=ctau,daughter_mass_GeV=daughter,
                    parent_mass_GeV=parent,x=fit['vx'],y=fit['vy'],z=fit['vz'],fit_valid=True,
                    fit_collection=collection,idx1=endpoint1,idx2=endpoint2,
                    idx1_is_dsa=key1[0],idx2_is_dsa=key2[0],normChi2=fit['normChi2'],
                    pair_id=f'{collection}:{pair_index}',source_file=path,entry=entry))
                event['valid_fit_count']+=1
        if event['valid_fit_count']:counters['events_with_fit']+=1
        elif not unavailable:counters['events_without_associated_stored_fit']+=1
    gen=[str(x) for x in access if 'genpart' in str(x).lower()]
    assert not gen,gen
    report=dict(input_file=path,sample=sample,ctau_mm=ctau,daughter_mass_GeV=daughter,
        parent_mass_GeV=parent,source_total_entries=total,entry_start=0,entry_stop=stop,
        full_file_processed=stop==total,entries=stop,seconds=time.monotonic()-start,
        counters=counters,fit_points=len(points),vertex_collection_read_errors=collection_errors,
        genpart_branch_access=gen,vertex_read_methods=vertex_read_methods,vertex_retry_errors=vertex_retry_errors,access_log=sorted(set(str(x) for x in access)))
    return rows,points,report


def worker(task):
    path,sample,cap,logfile=task
    warnings.simplefilter('ignore');LLPNanoAODSchema.warn_missing_crossrefs=False;sp.counter_defs={}
    try:
        result=extract_signal_file(path,sample,cap,logfile)
        Path(logfile).with_suffix('.payload.json').write_text(json.dumps(result,indent=2)+'\n')
        return dict(success=True,result=result)
    except Exception as exc:
        return dict(success=False,error=dict(input_file=path,sample=sample,exception=repr(exc),traceback=traceback.format_exc()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prefix',default='/tmp/signal800_reco_10k')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();prefix=Path(args.prefix)
    catalog_path=Path('/tmp/signal_800_lifetime_catalog.json')
    catalog=json.loads(catalog_path.read_text())
    models=sorted(catalog['samples'],key=lambda m:(m['daughter_mass_GeV'],m['ctau_mm']))
    assert len(models)==15 and all(m['parent_mass_GeV']==800 and m['generation_decay']=='2Mu2E' for m in models)
    model_map={m['sample']:m for m in models}
    plans=[];header_errors=[];allocations=[]
    for i,model in enumerate(models):
        quota=667 if i<10 else 666;remaining=quota
        allocations.append(dict(sample=model['sample'],parent_mass_GeV=model['parent_mass_GeV'],daughter_mass_GeV=model['daughter_mass_GeV'],ctau_mm=model['ctau_mm'],raw_event_budget=quota,expected_source_files=model['input_ROOT_files'],expected_full_production_events=model['processed_events']))
        for source in model['raw_ROOT_paths']:
            if remaining==0:break
            path=source.replace('root://cmseos.fnal.gov/','root://xcache/')
            try:
                with uproot.open(path,timeout=25) as f:total=f['Events'].num_entries
            except Exception as exc:
                header_errors.append(dict(sample=model['sample'],source_file=path,exception=repr(exc)));continue
            count=min(total,remaining)
            if not count:continue
            plans.append(dict(sample=model['sample'],input_file=path,entry_start=0,entry_stop=count,entries=count,source_total_entries=total))
            remaining-=count
        if remaining:raise RuntimeError(f'Could not allocate the fixed quota for {model["sample"]}: missing {remaining}')
    assert sum(p['entries'] for p in plans)==10000
    assert len({(p['input_file'],p['entry_start'],p['entry_stop']) for p in plans})==len(plans)
    plan_path=prefix.with_name(prefix.name+'_input_plan.json')
    plan_path.write_text(json.dumps(dict(raw_event_budget=10000,full_scan=False,model_allocations=allocations,files=plans,header_errors=header_errors),indent=2)+'\n')
    rows=[];points=[];reports=[];errors=[]
    jobs=[(p['input_file'],p['sample'],p['entry_stop'],f'{args.prefix}_{i:02d}.log') for i,p in enumerate(plans)]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(worker,job) for job in jobs]):
            result=future.result()
            if result['success']:
                er,pr,r=result['result'];spec=model_map[r['sample']]
                for value in er+pr:
                    assert value['parent_mass_GeV']==spec['parent_mass_GeV'] and value['daughter_mass_GeV']==spec['daughter_mass_GeV'] and value['ctau_mm']==spec['ctau_mm']
                rows.extend(er);points.extend(pr);reports.append(r)
                print(json.dumps({k:r[k] for k in ['sample','entries','seconds','counters','fit_points']}),flush=True)
            else:
                errors.append(result['error']);print(json.dumps({k:errors[-1][k] for k in ['sample','exception']}),flush=True)
    e=pd.DataFrame(rows,columns=EVENT_FIELDS);v=pd.DataFrame(points,columns=POINT_FIELDS)
    assert e.event_uid.is_unique
    assert set(v.event_uid)<=set(e.event_uid)
    if len(v):
        assert v.fit_valid.all() and np.isfinite(v[['x','y','z']]).all().all()
        assert not v.duplicated(['event_uid','fit_collection','pair_id']).any()
    e.to_csv(prefix.with_name(prefix.name+'_events.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    v.to_csv(prefix.with_name(prefix.name+'_points.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    model_samples=[]
    for spec in allocations:
        sample=spec['sample'];r=[x for x in reports if x['sample']==sample];ee=e[e['sample']==sample];vv=v[v['sample']==sample]
        model_samples.append(dict(**spec,processed_files=len(r),attempted_files=sum(p['sample']==sample for p in plans),
            processed_raw_events=sum(x['entries'] for x in r),selected_events=len(ee),raw_fit_points=len(vv),
            events_with_fit=int(ee.valid_fit_count.gt(0).sum()),events_with_unknown_vertex_io=int(ee.unavailable_vertex_collections.fillna('').ne('').sum()),
            no_associated_stored_fit=int((ee.valid_fit_count.eq(0)&ee.unavailable_vertex_collections.fillna('').eq('')).sum()),
            outside_full_detector_frame=int(((np.abs(vv.z)>1500)|(np.hypot(vv.x,vv.y)>1000)).sum()) if len(vv) else 0))
    processed=sum(r['entries'] for r in reports)
    metadata=dict(scope='Fixed 10,000 raw-event pilot across 15 signal lifetime models; no full-population claim',full_scan=False,
        raw_event_budget=10000,raw_events_attempted=10000,events_successfully_processed=processed,
        pilot_2000_merged=False,sampling='Models sorted by daughter mass then lifetime; first 10 get 667 raw events, last 5 get 666, starting from entry 0 of their first available input file(s)',
        selection_text='Explicit inclusive reconstructed-object baseline and leading mu-LJ; no DD, mass, isolation or ABCD filtering applied',
        baseline=CHANNEL,baseline_selection_file=SELECTION,baseline_selection_sha256=hashlib.sha256(Path(SELECTION).read_bytes()).hexdigest(),
        production_02_identical=False,nominal_or_VR_result=False,position_unit='cm',position_definition='Valid stored dimuon fit, with both typed original endpoints belonging to leading mu-LJ',
        position_unit_source='https://raw.githubusercontent.com/kerstinlovisa/LLPNanoAOD/main/LLPnanoAOD/plugins/MuonVertexTableProducer.cc',
        no_additional_DD_MJJ_ABCD_selection=True,genpart_accessed=False,raw_genWeight_only=True,luminosity_normalized=False,
        parent_mass_GeV=800,daughter_masses_GeV=[.25,1.2,5.],model_samples=model_samples,
        lifetimes_mm_by_daughter={str(m):sorted(x['ctau_mm'] for x in models if x['daughter_mass_GeV']==m) for m in [.25,1.2,5.]},
        files_attempted=len(plans),files_successful=len(reports),files_failed=len(errors),selected_events=len(e),fit_points=len(v),
        source_catalog=str(catalog_path),source_catalog_sha256=hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        files=reports,failures=errors,input_plan=str(plan_path),header_errors=header_errors,
        extractor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),adapter_sha256=hashlib.sha256(Path('/tmp/nominal_reco_abcd_extract.py').read_bytes()).hexdigest(),
        validation=dict(processed_total_is_exactly_10000=processed==10000,all_model_quotas_met=all(m['processed_raw_events']==m['raw_event_budget'] for m in model_samples),
                        genotype_coordinates_not_accessed=all(not r['genpart_branch_access'] for r in reports),event_uid_unique=True,finite_valid_coordinates=True),
        unavailable_vertex_interpretation='Vertex read failures are preserved as unknown, separately from a successful read with no associated stored fit; event ledgers remain present')
    prefix.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:metadata[k] for k in ['full_scan','raw_event_budget','events_successfully_processed','selected_events','fit_points','files_failed','validation']},indent=2))


if __name__=='__main__':main()

