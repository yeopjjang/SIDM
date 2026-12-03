"""Four-quadrant signed-RZ views of reconstructed signal dimuon vertices.

Detector envelopes are reflected; reconstructed vertex points are never copied
to another quadrant. No generator position is read or inferred.
"""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

from nominal_A_vertex_plot import detector_geometry, UNIT_TO_M, FIT_COLLECTIONS


CTAU_PALETTE = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7']


def _truth(series):
    return series.astype(str).str.strip().str.lower().isin(('true','1','1.0','yes'))


def prepare_signal_points(points, events, *, position_unit, lifetimes_mm=None):
    """Validate distinct event and vertex rows, retaining the actual z sign."""
    if position_unit not in UNIT_TO_M:
        raise ValueError('Explicit position_unit must be m, cm or mm.')
    frame = pd.DataFrame(points).copy().reset_index(drop=True)
    event_frame = pd.DataFrame(events).copy().reset_index(drop=True)
    required = {'event_uid','sample','ctau_mm','x','y','z'}
    if required-set(frame):
        raise ValueError('Missing point fields: '+', '.join(sorted(required-set(frame))))
    if not {'event_uid','sample','ctau_mm'}.issubset(event_frame):
        raise ValueError('Events need event_uid, sample and ctau_mm, including events without a stored vertex.')
    if event_frame.event_uid.isna().any() or not event_frame.event_uid.is_unique:
        raise ValueError('One row per nonmissing event_uid is required.')
    if 'fit_valid' not in frame and 'valid' not in frame:
        raise ValueError('An explicit valid or fit_valid flag is required.')
    for table in (frame,event_frame):
        table['ctau_mm'] = pd.to_numeric(table.ctau_mm,errors='raise').astype(float)
        if not (np.isfinite(table.ctau_mm)&table.ctau_mm.ge(0)).all():
            raise ValueError('Proper lifetimes must be finite nonnegative values in mm.')
    lifetimes = (sorted(set(float(value) for value in lifetimes_mm)) if lifetimes_mm is not None
                 else sorted(set(frame.ctau_mm)|set(event_frame.ctau_mm)))
    if not lifetimes or len(lifetimes)>len(CTAU_PALETTE):
        raise ValueError('Supply one to five proper lifetimes; all five may be listed even if some have zero selected events.')
    if not np.isfinite(lifetimes).all() or min(lifetimes)<0:
        raise ValueError('Metadata lifetimes must be finite nonnegative mm values.')
    if not frame.ctau_mm.isin(lifetimes).all() or not event_frame.ctau_mm.isin(lifetimes).all():
        raise ValueError('A row has a proper lifetime outside the requested model set.')
    reference=event_frame.set_index('event_uid')
    if not frame.event_uid.isin(reference.index).all():
        raise ValueError('A vertex points to an event missing from the selected-event table.')
    for field in ('sample','ctau_mm'):
        expected=reference[field].reindex(frame.event_uid).to_numpy()
        if not (expected==frame[field].to_numpy()).all():
            raise ValueError('Event/vertex rows disagree about '+field)
    if {'fit_collection','pair_id'}.issubset(frame):
        if frame.duplicated(['event_uid','fit_collection','pair_id']).any():
            raise ValueError('Duplicate stored muon-pair vertices would duplicate scatter points.')
    valid=pd.Series(True,index=frame.index)
    for field in ('valid','fit_valid'):
        if field in frame:valid&=_truth(frame[field])
    xyz=frame[['x','y','z']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    finite=np.isfinite(xyz).all(axis=1)
    keep=np.asarray(valid&finite)
    shown=frame.loc[keep].copy()
    positions=xyz[keep]*UNIT_TO_M[position_unit]
    shown['z_m']=positions[:,2]
    # y==0 belongs to the positive half-plane. An actual r=0 point stays zero.
    shown['signed_r_m']=np.where(positions[:,1]>=0,1.,-1.)*np.hypot(positions[:,0],positions[:,1])
    if 'fit_collection' not in shown:shown['fit_collection']='Muon-pair fit'
    shown['fit_collection']=shown.fit_collection.fillna('Muon-pair fit').astype(str)
    stats=[]
    for ctau in lifetimes:
        event_rows=event_frame.loc[event_frame.ctau_mm.eq(ctau)]
        listed=frame.ctau_mm.eq(ctau)
        vertices=shown.loc[shown.ctau_mm.eq(ctau)]
        stats.append(dict(ctau_mm=ctau,selected_events=len(event_rows),displayed_vertices=len(vertices),
                          events_with_valid_vertices=vertices.event_uid.nunique(),
                          events_without_associated_stored_vertex=len(event_rows)-frame.loc[listed,'event_uid'].nunique(),
                          invalid_fit_flag_rows=int((listed&~valid).sum()),
                          invalid_xyz_rows=int((listed&valid&~finite).sum())))
    return shown,event_frame,pd.DataFrame(stats),lifetimes


def _signed_detector(ax, shapes):
    """Reflect only XML detector envelopes to the four signed-RZ quadrants."""
    for shape in shapes:
        for z_sign in (-1.,1.):
            for r_sign in (-1.,1.):
                polygon=shape['polygon']*np.array([z_sign,r_sign])
                ax.add_patch(Polygon(polygon,closed=True,facecolor=shape['facecolor'],
                             edgecolor=shape['edgecolor'],alpha=.38,linewidth=.65,zorder=0))
    ax.axhline(0,color='#707780',lw=.55,zorder=1)
    ax.axvline(0,color='#707780',lw=.55,zorder=1)
    ax.set_axisbelow(True)
    ax.grid(alpha=.17,lw=.6)
    ax.tick_params(direction='in',top=True,right=True)
    for spine in ax.spines.values():
        spine.set_visible(True);spine.set_color('#414950')


def _count_label(number, singular, plural):
    return f'{int(number)} '+(singular if number==1 else plural)


def _display_subset(frame, lifetimes, max_points_per_lifetime):
    """Select a reproducible, order-independent subset; never alter raw statistics."""
    if max_points_per_lifetime is not None and (
            not isinstance(max_points_per_lifetime,int) or max_points_per_lifetime<=0):
        raise ValueError('max_points_per_lifetime must be a positive integer or None.')
    selected=[]
    for ctau in lifetimes:
        group=frame.loc[frame.ctau_mm.eq(ctau)].copy()
        if max_points_per_lifetime is not None and len(group)>max_points_per_lifetime:
            fields=['event_uid','sample','fit_collection']
            if 'pair_id' in group:
                fields.append('pair_id')
            else:
                fields.extend(field for field in ('idx1','idx2','idx1_is_dsa','idx2_is_dsa') if field in group)
                fields.extend(['x','y','z'])
            keys=group[fields].fillna('').astype(str).agg('|'.join,axis=1)
            group['_display_hash']=keys.map(lambda key:hashlib.sha256(
                ('signal-vertex-display-v1|'+key).encode()).hexdigest())
            group=group.sort_values('_display_hash',kind='stable').iloc[:max_points_per_lifetime]
        selected.append(group)
    return pd.concat(selected,ignore_index=True) if selected else frame.iloc[:0].copy()


def _metadata_value_by_ctau(values, ctau):
    for key,value in dict(values or {}).items():
        if float(key)==ctau:return value
    return None


def make_signal_vertex_figure(points, events, metadata=None, *, position_unit=None,
                              overview_limits_m=(15.,10.), zoom_limits_m=(3.1,1.3),
                              marker_by_collection=False,max_points_per_lifetime=2500):
    """Return (Figure, audit): one reconstructed vertex point per view.

    Points: event_uid,sample,ctau_mm,x,y,z,fit_valid(or valid); optional
    fit_collection,pair_id. Events: one row/event with event_uid,sample,ctau_mm.
    Metadata lifetimes_mm may list the full five-value catalog, including
    samples that have no selected event. Model labels come from metadata.
    No weight normalization, proper lifetime inference or truth position is used.
    """
    metadata=dict(metadata or {})
    position_unit=position_unit or metadata.get('position_unit')
    shown,event_frame,stats,lifetimes=prepare_signal_points(
        points,events,position_unit=position_unit,lifetimes_mm=metadata.get('lifetimes_mm'))
    if shown.empty and not metadata.get('allow_empty',False):
        raise ValueError('No actual reconstructed vertex positions; do not substitute an empty or synthetic result.')
    for limits in (overview_limits_m,zoom_limits_m):
        if len(limits)!=2 or not np.isfinite(limits).all() or min(limits)<=0:
            raise ValueError('View limits must be positive (max_abs_z,max_abs_signed_r).')
    shapes,tracker_limits,geometry_sources=detector_geometry()
    raw=shown
    displayed=_display_subset(raw,lifetimes,max_points_per_lifetime)
    stats['raw_valid_vertices']=stats.displayed_vertices
    stats['displayed_vertices']=[int(displayed.ctau_mm.eq(ctau).sum()) for ctau in lifetimes]
    stats['displayed_events']=[displayed.loc[displayed.ctau_mm.eq(ctau),'event_uid'].nunique()
                               for ctau in lifetimes]
    stats['input_events']=[_metadata_value_by_ctau(metadata.get('input_events_by_ctau'),ctau)
                           for ctau in lifetimes]
    radial_reference=tracker_limits[1]
    stats['outside_tracker_envelope_radius_vertices']=[int((raw.ctau_mm.eq(ctau)
                                        &raw.signed_r_m.abs().gt(radial_reference)).sum()) for ctau in lifetimes]
    stats['outside_tracker_envelope_radius_fraction']=[
        (count/n if n else None) for count,n in zip(stats.outside_tracker_envelope_radius_vertices,
                                                   stats.raw_valid_vertices)]
    for row in stats.itertuples(index=False):
        if pd.notna(row.input_events) and (row.input_events<row.selected_events or row.input_events<0):
            raise ValueError('Input event coverage is smaller than the selected-event count.')
    colors=dict(zip(lifetimes,CTAU_PALETTE))
    outside={}
    raw_outside={}
    raw_outside_fraction={}
    with plt.rc_context({'font.size':11,'axes.labelsize':11,'axes.titlesize':12}):
        fig,axes=plt.subplots(1,2,figsize=(15.8,10.2),layout='constrained')
        fig.get_layout_engine().set(rect=(0,.32,1,.48),h_pad=.08,w_pad=.10)
        for column,ax in enumerate(axes):
            _signed_detector(ax,shapes)
            for ctau in lifetimes:
                group=displayed.loc[displayed.ctau_mm.eq(ctau)]
                groups=group.groupby('fit_collection',sort=True) if marker_by_collection else [('all',group)]
                for collection,vertices in groups:
                    marker=FIT_COLLECTIONS.get(collection,('o',collection))[0] if marker_by_collection else 'o'
                    ax.scatter(vertices.z_m,vertices.signed_r_m,marker=marker,color=colors[ctau],
                               s=23 if column==0 else 30,alpha=.78,edgecolors='white',
                               linewidths=.35,zorder=4)
            z_limit,r_limit=overview_limits_m if column==0 else zoom_limits_m
            ax.set(xlim=(-z_limit,z_limit),ylim=(-r_limit,r_limit),
                   xlabel=r'Vertex $z$ [m]',ylabel=r'Signed $r_s=s_y\sqrt{x^2+y^2}$ [m]',
                   title='CMS detector overview' if column==0 else 'Central tracker zoom')
            ax.set_box_aspect(r_limit/z_limit)
            key='cms_overview' if column==0 else 'tracker_zoom'
            inside=displayed.z_m.abs().le(z_limit)&displayed.signed_r_m.abs().le(r_limit)
            raw_inside=raw.z_m.abs().le(z_limit)&raw.signed_r_m.abs().le(r_limit)
            outside[key]=len(displayed)-int(inside.sum())
            raw_outside[key]=len(raw)-int(raw_inside.sum())
            raw_outside_fraction[key]=raw_outside[key]/len(raw) if len(raw) else None
            outside_percent=(f'{100.*raw_outside_fraction[key]:.2g}%'
                             if raw_outside_fraction[key] is not None else 'n/a')
            ax.text(.98,.97,f'Raw within axes: {int(raw_inside.sum())}/{len(raw)} vertices'
                    +f'\nShown within axes: {int(inside.sum())}/{len(displayed)}'
                    +f'\nRaw outside axes: {raw_outside[key]} ({outside_percent})',
                    transform=ax.transAxes,ha='right',va='top',fontsize=9,
                    bbox=dict(facecolor='white',edgecolor='#cbd0d5',alpha=.94))
            if column==0:
                for text,z,r in [('Tracker',1.2,1.),('ECAL',2.,1.6),('Calorimeters',2.7,2.5),
                                 ('Solenoid',4.5,3.4),('Muon system',4.0,7.2)]:
                    ax.text(z,r,text,ha='center',va='center',fontsize=8.5,color='#626d79',zorder=1)
        title=metadata.get('title','Signal MC — reconstructed dimuon fit positions')
        status=metadata.get('status_text','PREVIEW — bounded MC sample')
        if metadata.get('synthetic',False):
            status='SYNTHETIC LAYOUT TEST — NOT MC DATA'
            fig.text(.5,.52,'SYNTHETIC TEST — NOT MC DATA',ha='center',va='center',
                     rotation=17,fontsize=27,weight='bold',color='#c43b3b',alpha=.3)
        fig.text(.5,.985,title,ha='center',va='top',fontsize=15,weight='medium')
        fig.text(.5,.945,status,ha='center',va='top',fontsize=11.5,color='#955315')
        fig.text(.5,.907,metadata.get('selection_text','Reco selection definition not supplied'),
                 ha='center',va='top',fontsize=10.5)
        fig.text(.5,.873,metadata.get('coverage_text','Sample coverage not supplied'),
                 ha='center',va='top',fontsize=10,color='#596471')
        handles=[]
        for row in stats.itertuples(index=False):
            input_text=(f'{int(row.input_events):,}' if pd.notna(row.input_events) else 'not supplied')
            handles.append(Line2D([],[],ls='',marker='o',color=colors[row.ctau_mm],markersize=7,
                           label=(rf'$c\tau={row.ctau_mm:g}$ mm — input {input_text}; '
                                  +f'selected {int(row.selected_events):,}\n'
                                  +f'Fits {int(row.raw_valid_vertices):,}; shown {int(row.displayed_vertices):,}')))
        columns=min(3,len(handles))
        rows=int(np.ceil(len(handles)/columns))
        display_order=[row*columns+column for column in range(columns) for row in range(rows)
                       if row*columns+column<len(handles)]
        fig.legend(handles=[handles[index] for index in display_order],loc='lower center',
                   bbox_to_anchor=(.5,.205),ncol=columns,frameon=False,fontsize=9.5)
        if marker_by_collection:
            collection_handles=[Line2D([],[],ls='',marker=FIT_COLLECTIONS.get(name,('o',name))[0],
                               color='#4b5563',markersize=6,label=FIT_COLLECTIONS.get(name,('o',name))[1])
                                for name in sorted(displayed.fit_collection.unique())]
            if collection_handles:
                fig.legend(handles=collection_handles,loc='lower center',bbox_to_anchor=(.5,.175),
                           ncol=min(3,len(collection_handles)),frameon=False,fontsize=9)
        absent='; '.join(f'{row.ctau_mm:g} mm: {row.events_without_associated_stored_vertex}'
                        for row in stats.itertuples(index=False))
        fig.text(.5,.153,'No associated stored vertex — '+absent+'.',ha='center',fontsize=9)
        thinning_text=(f'At most {max_points_per_lifetime:,} vertices per lifetime shown; '
                       if max_points_per_lifetime is not None else 'All valid vertices shown; ')
        fig.text(.5,.126,thinning_text+'all counts and outlier fractions use the full selected data.',
                 ha='center',fontsize=9)
        fig.text(.5,.099,r'$s_y=+1$ for $y\geq0$, $s_y=-1$ for $y<0$; '
                 'azimuth halves are folded onto signed radius; actual z sign is retained.',
                 ha='center',fontsize=9,color='#596471')
        fig.text(.5,.072,'Each stored reconstructed vertex appears once per view; only detector '
                 'envelopes are reflected to four quadrants.',ha='center',fontsize=9,color='#596471')
        fig.text(.5,.045,'Unweighted spatial shapes, not relative rates or efficiencies. '
                 'Reconstructed fit positions; CMS XML envelopes are not a material-budget model.',
                 ha='center',fontsize=9,color='#596471')
    counts=stats.astype(object).where(pd.notna(stats),None).to_dict('records')
    result=dict(position_unit=position_unit,lifetimes_mm=lifetimes,
                event_vertex_counts=counts,raw_valid_vertices=len(raw),displayed_vertices=len(displayed),
                outside_axes=outside,raw_outside_axes=raw_outside,raw_outside_fraction=raw_outside_fraction,
                radial_reference_m=radial_reference,
                display_thinning=dict(max_points_per_lifetime=max_points_per_lifetime,
                                      algorithm='SHA256(signal-vertex-display-v1|event_uid|sample|fit_collection|pair_id), ascending'),
                overview_limits_m=list(overview_limits_m),
                zoom_limits_m=list(zoom_limits_m),geometry_xml_sha256=geometry_sources,
                signed_radius_definition='r_s=+hypot(x,y) if y>=0 else -hypot(x,y); actual signed z',
                vertex_mirroring=False,unweighted_positions=True,event_weights_used=False,
                synthetic=bool(metadata.get('synthetic',False)),
                model_label=metadata.get('model_label'),
                coordinate_unit_producer_source=metadata.get('coordinate_unit_producer_source'))
    return fig,result


def write_signal_vertex_plot(points,png_path,events,metadata=None,**kwargs):
    path=Path(png_path)
    if path.suffix.lower()!='.png':raise ValueError('Only PNG output is supported.')
    figure,audit=make_signal_vertex_figure(points,events,metadata,**kwargs)
    path.parent.mkdir(parents=True,exist_ok=True)
    figure.savefig(path,dpi=170,bbox_inches='tight',facecolor='white')
    plt.close(figure)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('points_csv',type=Path)
    parser.add_argument('events_csv',type=Path)
    parser.add_argument('metadata_json',type=Path)
    parser.add_argument('output_png',type=Path)
    parser.add_argument('--audit-json',type=Path)
    args=parser.parse_args()
    metadata=json.loads(args.metadata_json.read_text())
    audit=write_signal_vertex_plot(pd.read_csv(args.points_csv),args.output_png,
                                   pd.read_csv(args.events_csv),metadata,
                                   position_unit=metadata.get('position_unit'))
    if args.audit_json:args.audit_json.write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output_png),vertices=audit['displayed_vertices'],
                         lifetimes_mm=audit['lifetimes_mm']),indent=2))


if __name__=='__main__':main()
