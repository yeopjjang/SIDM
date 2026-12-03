"""Bounded reco-only ABCD preview using an explicitly named existing baseline."""
from pathlib import Path
import argparse
import contextlib
import json
import sys
import time
import traceback
import warnings
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import awkward as ak
import numpy as np
import pandas as pd
import uproot

SIDM = Path('/home/cms-jovyan/workspace/CMS-SIDM-PR/sidm')
sys.path.insert(0, str(SIDM.parent))
from coffea.nanoevents import NanoEventsFactory
from sidm.tools.llpnanoaodschema import LLPNanoAODSchema
from sidm.tools.sidm_processor import SidmProcessor
import sidm.tools.sidm_processor as sp
from sidm.definitions.objects import preLj_objs
from sidm.tools.utilities import flatten

CHANNEL = 'data_control_region_1muLj_1egmLj'
VERTICES = ['DSAMuonVertex', 'PatDSAMuonVertex', 'PatMuonVertex']
POINT_FIELDS = ['event_uid','sample','plane','region','x','y','z','fit_valid','fit_collection',
                'idx1','idx2','idx1_is_dsa','idx2_is_dsa','normChi2','pair_id']
EVENT_FIELDS = ['event_uid','sample','plane','region','event_weight','source_file','entry',
                'mu_iso','egm_iso','abs_dphi','mass','mu_pixhits','egm_losthits','valid_fit_count']


def clean_reco_object(fn):
    def evaluate(events):
        obj = fn(events)
        for field in list(getattr(obj, 'fields', [])):
            if 'genpart' in field.lower() or field.lower().startswith('gen'):
                obj = ak.without_field(obj, field)
        return obj
    return evaluate


class Capture:
    hist = None
    objs = None
    def fill(self, objs, weights, verbose=False):
        self.objs = objs


class RecoPreviewProcessor(SidmProcessor):
    def __init__(self, channel=CHANNEL, selection_file=None):
        super().__init__([channel], [], lj_reco_choices=['0.4'])
        self.selection_file=selection_file
        self.capture = Capture()
        self.obj_defs = {key: clean_reco_object(fn) for key, fn in preLj_objs.items()
                         if not key.startswith('gen') and key != 'fs_gens'}
        self.obj_defs['event_identity'] = lambda e: ak.zip({
            'run':e.run, 'lumi':e.luminosityBlock, 'event':e.event,
            'entry':np.arange(len(e), dtype=np.int64)})
        self.postLj_objs = dict(self.postLj_objs)
        self.postLj_objs_MC = {}

    def build_histograms(self):
        return {'capture': self.capture}

    def build_cuts(self):
        if not self.selection_file:
            return super().build_cuts()
        import yaml
        menu=yaml.safe_load(Path(self.selection_file).read_text())
        result={}
        for channel in self.channel_names:
            cuts=menu[channel]
            item=dict(obj={},preLj_obj={},lj={},postLj_obj={},evt={})
            item['obj']={name:flatten(values) for name,values in cuts['obj_cuts'].items()}
            item['preLj_obj']={name:flatten(values) for name,values in cuts.get('preLj_obj_cuts',{}).items()}
            for name,values in cuts.get('postLj_obj_cuts',{}).items():
                item['lj' if name=='ljs' else 'postLj_obj'][name]=flatten(values)
            item['evt']=flatten(cuts.get('evt_cuts',[]))
            result[channel]=item
        return result


def extract_file(path, sample, limit, logfile, channel=CHANNEL, selection_file=None, plane_mode='DD'):
    start = time.monotonic()
    with uproot.open(path, timeout=30) as f:
        total_entries = f['Events'].num_entries
        entries = min(total_entries, limit)
    access_log = []
    events = NanoEventsFactory.from_root(
        {path:'Events'}, entry_start=0, entry_stop=entries,
        schemaclass=LLPNanoAODSchema, mode='virtual', access_log=access_log,
        metadata={'dataset':sample,'is_data':False,'year':'2018','skim_factor':1.,
                  'entrystart':0,'entrystop':entries}, uproot_options={'timeout':30}).events()
    processor = RecoPreviewProcessor(channel,selection_file)
    with logfile.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        processor.process(events)
    objs = processor.capture.objs
    if objs is None:
        raise RuntimeError('The processor did not reach the capture sink.')
    mu, egm = objs['mu_ljs'][:,0], objs['egm_ljs'][:,0]
    pix = ak.fill_none(ak.max(mu.muons.trkNumPixelHits, axis=-1), np.nan)
    lost = ak.fill_none(ak.min(egm.egamma.lostHits, axis=-1), np.nan)
    phi, mass = abs(mu.delta_phi(egm)), (mu+egm).mass
    mu_dd = pix <= 2
    egm_dd = lost >= 1
    planes=np.where(ak.to_numpy(mu_dd),np.where(ak.to_numpy(egm_dd),'DD','DP'),
                    np.where(ak.to_numpy(egm_dd),'PD','PP'))
    dd = mu_dd & egm_dd
    dd_mass = dd & (mass >= 150)
    dd_mass_egmiso = dd_mass & (egm.isolation >= 0) & (egm.isolation < .5)
    classification_valid=(np.isfinite(mu.isolation)&np.isfinite(egm.isolation)
                          &np.isfinite(pix)&np.isfinite(lost)&np.isfinite(phi)&np.isfinite(mass))
    strict_dd = dd_mass_egmiso & (mu.isolation >= 0) & classification_valid
    plane_mass=(mass>=150)&((planes=='DD')|((planes=='DP')&(mass<400))|(((planes=='PP')|(planes=='PD'))&(mass<800)))
    common=(mu.isolation>=0)&(egm.isolation>=0)&(egm.isolation<.5)&classification_valid
    selected = (plane_mass&common) if plane_mode=='all' else strict_dd
    records, points = [], []
    raw_idx_checks = {}
    for name in ['Muon','DSAMuon']:
        idx = events[name].idx
        raw_idx_checks[name] = dict(
            equals_local_index=bool(ak.all(idx == ak.local_index(idx, axis=1))),
            nonlocal_index_entries=int(ak.sum(idx != ak.local_index(idx, axis=1))),
            all_finite_nonnegative_integer=bool(ak.all(np.isfinite(idx) & (idx >= 0) & (idx == np.floor(idx)))),
            all_unique_within_event=all(len(x) == len(set(x)) for x in ak.to_list(idx)))
        assert raw_idx_checks[name]['all_finite_nonnegative_integer']
        assert raw_idx_checks[name]['all_unique_within_event']
    counts = dict(baseline_events=len(mu), selected_DD_events=int(ak.sum(strict_dd)),
                  selected_all_plane_events=int(ak.sum(selected)),
                  invalid_fit=0, nonfinite_fit=0, unmatched_fit=0,
                  ambiguous_constituent_event=0, same_endpoint_fit=0,
                  invalid_vertex_endpoint=0, invalid_constituent_event=0,
                  invalid_classification=int(ak.sum(~classification_valid)),
                  missing_fit_collection=0, selected_events_without_associated_stored_vertex=0)
    counts.update(after_mu_D=int(ak.sum(mu_dd)),after_DD=int(ak.sum(dd)),
                  after_DD_mass=int(ak.sum(dd_mass)),after_DD_mass_egmiso=int(ak.sum(dd_mass_egmiso)),
                  after_common=int(ak.sum(selected)),buffer_events=int(ak.sum(selected & (phi>=2.4) & (phi<2.6))))
    counts['plane_stages']={plane:dict(
        displacement_state=int(ak.sum(classification_valid&(planes==plane))),
        mass_window=int(ak.sum(classification_valid&(planes==plane)&plane_mass)),
        common_selection=int(ak.sum(selected&(planes==plane)))) for plane in ['DD','PP','PD','DP']}
    scalar = lambda x: ak.to_numpy(x)
    values = {key:scalar(value) for key,value in dict(
        mu_iso=mu.isolation,egm_iso=egm.isolation,abs_dphi=phi,mass=mass,
        mu_pixhits=pix,egm_losthits=lost).items()}
    identities = ak.to_list(objs['event_identity']) if int(ak.sum(selected)) else []
    for index in np.flatnonzero(scalar(selected)):
        ident = identities[index]; entry = int(ident['entry'])
        event_uid = f'{sample}:{path}:{entry}:{ident["run"]}:{ident["lumi"]}:{ident["event"]}'
        s = {key:float(value[index]) for key,value in values.items()}
        region = ('A' if s['mu_iso'] < .30 else 'B') if s['abs_dphi'] >= 2.6 else (
                  ('C' if s['mu_iso'] < .30 else 'D') if s['abs_dphi'] < 2.4 else 'buffer')
        plane=str(planes[index])
        event = dict(event_uid=event_uid,sample=sample,plane=plane,region=region,
                     event_weight=float(objs['evt_weights'][index]),source_file=path,entry=entry,
                     **s,valid_fit_count=0)
        records.append(event)
        if region == 'buffer':
            continue
        constituent_keys = []
        invalid_constituent = False
        for is_dsa, role in [(False,'pfMuons'),(True,'dsaMuons')]:
            for i in ak.to_list(mu[role][index].idx):
                if not np.isfinite(i) or i < 0 or i != np.floor(i):
                    invalid_constituent = True
                else:
                    constituent_keys.append((is_dsa,int(i)))
        if invalid_constituent:
            counts['invalid_constituent_event'] += 1
            continue
        keyset = set(constituent_keys)
        if len(keyset) != len(constituent_keys):
            counts['ambiguous_constituent_event'] += 1
            continue
        raw_keysets = {
            False:set(int(i) for i in ak.to_list(events.Muon.idx[entry])),
            True:set(int(i) for i in ak.to_list(events.DSAMuon.idx[entry]))}
        assert all(i in raw_keysets[dsa] for dsa,i in constituent_keys)
        for collection in VERTICES:
            if collection not in events.fields:
                counts['missing_fit_collection'] += 1
                continue
            fields = ['isValid','vx','vy','vz','originalMuonIdx1','originalMuonIdx2',
                      'isDSAMuon1','isDSAMuon2','normChi2']
            vertex_records = ak.to_list(events[collection][fields][entry])
            for pair_index, fit in enumerate(vertex_records):
                endpoints = [fit['originalMuonIdx1'], fit['originalMuonIdx2']]
                flags = [fit['isDSAMuon1'], fit['isDSAMuon2']]
                if (not np.isfinite(endpoints + flags).all()
                        or any(i < 0 or i != np.floor(i) for i in endpoints)
                        or any(flag not in [0,1] for flag in flags)):
                    counts['invalid_vertex_endpoint'] += 1; continue
                key1 = (bool(fit['isDSAMuon1']),int(fit['originalMuonIdx1']))
                key2 = (bool(fit['isDSAMuon2']),int(fit['originalMuonIdx2']))
                if key1 == key2:
                    counts['same_endpoint_fit'] += 1; continue
                if key1 not in keyset or key2 not in keyset:
                    counts['unmatched_fit'] += 1; continue
                if fit['isValid'] != 1:
                    counts['invalid_fit'] += 1; continue
                if not np.isfinite([fit['vx'],fit['vy'],fit['vz']]).all():
                    counts['nonfinite_fit'] += 1; continue
                points.append(dict(event_uid=event_uid,sample=sample,plane=plane,region=region,
                    x=fit['vx'],y=fit['vy'],z=fit['vz'],fit_valid=True,fit_collection=collection,
                    idx1=key1[1],idx2=key2[1],idx1_is_dsa=key1[0],idx2_is_dsa=key2[0],
                    normChi2=fit['normChi2'],pair_id=f'{collection}:{pair_index}'))
                event['valid_fit_count'] += 1
        if event['valid_fit_count'] == 0:
            counts['selected_events_without_associated_stored_vertex'] += 1
    gen_access = [str(x) for x in access_log if 'genpart' in str(x).lower()]
    assert not gen_access, gen_access
    return records, points, dict(input_file=path,sample=sample,entries=entries,
        source_total_entries=total_entries,entry_start=0,entry_stop=entries,
        seconds=time.monotonic()-start,counts=counts,genpart_branch_access=gen_access,
        raw_idx_checks=raw_idx_checks,access_log=sorted(set(str(x) for x in access_log)))


def worker(task):
    path,sample,limit,logfile,channel,selection_file,plane_mode=task
    warnings.simplefilter('ignore');LLPNanoAODSchema.warn_missing_crossrefs=False
    sp.counter_defs={}
    try:
        payload=extract_file(path,sample,limit,Path(logfile),channel,selection_file,plane_mode)
        payload[2].update(baseline=channel,baseline_selection_file=selection_file)
        Path(logfile).with_suffix('.payload.json').write_text(json.dumps(payload,indent=2)+'\n')
        return {'success':True,'payload':payload}
    except Exception as exc:
        return {'success':False,'failure':dict(input_file=path,exception=repr(exc),traceback=traceback.format_exc())}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--max-files',type=int,default=2)
    parser.add_argument('--max-events',type=int,default=100000)
    parser.add_argument('--start-file',type=int,default=0)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--samples',default='QCD_Pt800To1000,QCD_Pt1000')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--file-event-cap',type=int,default=10000)
    parser.add_argument('--channel',default=CHANNEL)
    parser.add_argument('--selection-file')
    parser.add_argument('--plane-mode',choices=['DD','all'],default='DD')
    parser.add_argument('--balanced-all',action='store_true')
    parser.add_argument('--include-dd-reference')
    parser.add_argument('--prefix',default='/tmp/nominal_reco_abcd_preview')
    args=parser.parse_args();prefix=Path(args.prefix)
    import yaml
    base=SIDM/'studies/ABCD_plane_summary/ABCD_6D_inclusive_eHEM_skimv1_v1_bkg_merged_samples_v1'
    samples=sorted(p.name.removesuffix('.meta.yaml') for p in base.glob('*.meta.yaml')) if args.samples=='all' else args.samples.split(',')
    lists={s:yaml.safe_load((base/(s+'.meta.yaml')).read_text())['samples'][0]['files'] for s in samples}
    primary={'QCD_Pt80To120','QCD_Pt170To300','QCD_Pt300To470','QCD_Pt470To600','QCD_Pt600To800','QCD_Pt800To1000','QCD_Pt1000'}
    tasks=[(sample,lists[sample][index]) for index in range(40) for sample in samples
           if not args.balanced_all or index<(10 if sample in primary else 2)]
    if args.include_dd_reference:
        reference=pd.read_csv(args.include_dd_reference)
        tasks=list(zip(reference['sample'],reference['source_file']))+tasks
    warnings.simplefilter('ignore');LLPNanoAODSchema.warn_missing_crossrefs=False
    sp.counter_defs={}
    event_rows=[];point_rows=[];reports=[];failures=[];seen=0
    if args.resume and prefix.with_suffix('.json').exists():
        old=json.loads(prefix.with_suffix('.json').read_text())
        reports=old['files'];failures=old['failures'];seen=old['events_read']
        event_rows=pd.read_csv(prefix.with_name(prefix.name+'_events.csv')).to_dict('records')
        point_rows=pd.read_csv(prefix.with_name(prefix.name+'_points.csv')).to_dict('records')
    processed_paths={r['input_file'] for r in reports+failures}
    tasks=[(s,p.replace('root://cmseos.fnal.gov/','root://xcache/')) for s,p in tasks]
    tasks=list(dict.fromkeys(tasks))
    tasks=[(s,p) for s,p in tasks if p not in processed_paths][args.start_file:args.start_file+args.max_files]
    budget=args.max_events-seen; jobs=[]
    for number,(sample,path) in enumerate(tasks,len(reports)+len(failures)):
        if budget<=0:break
        cap=min(args.file_event_cap,budget);budget-=cap
        jobs.append((path,sample,cap,f'{args.prefix}_batch_{number:03d}.log',args.channel,args.selection_file,args.plane_mode))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for done in as_completed([pool.submit(worker,job) for job in jobs]):
            result=done.result()
            if result['success']:
                er,pr,report=result['payload']
                seen+=report['entries'];event_rows.extend(er);point_rows.extend(pr);reports.append(report)
                print(json.dumps({k:report[k] for k in ['sample','entries','seconds','counts']}),flush=True)
            else:
                failures.append(result['failure'])
                print(json.dumps({k:failures[-1][k] for k in ['input_file','exception']}),flush=True)
    pd.DataFrame(event_rows,columns=EVENT_FIELDS).to_csv(prefix.with_name(prefix.name+'_events.csv'),index=False)
    pd.DataFrame(point_rows,columns=POINT_FIELDS).to_csv(prefix.with_name(prefix.name+'_points.csv'),index=False)
    metadata=dict(baseline=args.channel,baseline_validated=False,production_02_identical=False,
        selection_text=('Derived inclusive multiplicity with existing control object/LJ/role cuts' if args.selection_file else 'Existing =2-LJ, exactly one mu-LJ and one EGM-LJ baseline')+('; DD MJJ>=150; PP/PD VR 150<=MJJ<800; DP VR 150<=MJJ<400' if args.plane_mode=='all' else '; DD; MJJ>=150')+'; 0<=I_EGM<0.5; current buffer ABCD',
        baseline_selection_file=args.selection_file,
        baseline_selection_sha256=hashlib.sha256(Path(args.selection_file).read_bytes()).hexdigest() if args.selection_file else None,
        scope='Bounded background MC file subset; no claim of full production coverage',
        plane_mode=args.plane_mode,plane_windows_GeV={'DD':[150,None],'PP':[150,800],'PD':[150,800],'DP':[150,400]},
        samples_requested=samples,samples_successful=sorted({r['sample'] for r in reports}),
        position_unit='cm',position_definition='Valid dimuon fit with both typed original indices in selected leading mu-LJ',
        event_weight_normalization='Raw genWeight only; not luminosity normalized; figure uses unweighted event/vertex counts',
        missing_vertex_interpretation='No associated stored vertex; producer already omits invalid or DCA>15cm fits, so this is not a measured fit-failure rate',
        nominal_A_data_evaluated=False,genpart_accessed=False,events_read=seen,files=reports,failures=failures,
        region_events=pd.Series([r['region'] for r in event_rows],dtype=str).value_counts().to_dict(),
        region_fit_points=pd.Series([r['region'] for r in point_rows],dtype=str).value_counts().to_dict(),
        plane_region_events={plane:{region:sum(e['plane']==plane and e['region']==region for e in event_rows) for region in ['A','B','C','D','buffer']} for plane in ['DD','PP','PD','DP']},
        plane_region_fit_points={plane:{region:sum(e['plane']==plane and e['region']==region for e in point_rows) for region in ['A','B','C','D']} for plane in ['DD','PP','PD','DP']})
    prefix.with_suffix('.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k not in ['files','failures']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
