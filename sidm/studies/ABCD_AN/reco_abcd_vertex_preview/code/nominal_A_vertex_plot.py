"""Draw nominal-A background truth/reco positions; write PNG only.

Input point rows represent particles (truth) or fitted muon pairs (reco).
Event yields are computed only from a separate, unique-event table.
This module does not infer detector interaction points from track references.
"""

from functools import lru_cache
from pathlib import Path
import argparse
import ast
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd


CMSSW_SRC = Path('/cvmfs/cms.cern.ch/el9_amd64_gcc13/cms/cmssw/CMSSW_16_0_0/src')
GEOMETRY_CONFIG = 'Geometry/CMSCommonData/python/cmsExtendedGeometry2018XML_cfi.py'
POINT_COLUMNS = ('event_uid', 'sample', 'role', 'kind', 'x', 'y', 'z')
ROLE_STYLES = {'mu': ('o', r'$\mu$-LJ'), 'egm': ('^', 'EGM-LJ')}
UNIT_TO_M = {'m': 1., 'cm': .01, 'mm': .001}
DEFAULT_SELECTION = (r'DD, $M_{JJ}\geq150$ GeV; $I_\mu<0.30$, '
                     r'$I_{\rm EGM}<0.50$, $|\Delta\phi|\geq2.6$')


def _tag(element):
    return element.tag.rsplit('}', 1)[-1]


class _GeometryXML:
    """Resolve the few DDD constants needed by the imported 2018 envelopes."""

    def __init__(self, source=CMSSW_SRC):
        self.source = Path(source)
        config = self.source / GEOMETRY_CONFIG
        tree = ast.parse(config.read_text())
        paths = [node.value for node in ast.walk(tree)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)
                 and node.value.startswith('Geometry/') and node.value.endswith('.xml')]
        self.constants, self.solids, self.used = {}, {}, {config}
        self.cache = {}
        for relative in paths:
            path = self.source / relative
            if not path.is_file():
                continue
            namespace = path.stem
            root = ET.parse(path).getroot()
            for section in root.iter():
                if _tag(section) == 'Constant' and 'value' in section.attrib:
                    name = section.attrib['name']
                    key = name if ':' in name else namespace + ':' + name
                    self.constants[key] = (section.attrib['value'], namespace, path)
                elif _tag(section) in ('Polycone', 'Tubs') and 'name' in section.attrib:
                    name = section.attrib['name']
                    key = name if ':' in name else namespace + ':' + name
                    self.solids[key] = (section, namespace, path)

    def value(self, expression, namespace):
        def substitute(match):
            name = match.group(1)
            key = name if ':' in name else namespace + ':' + name
            if key not in self.cache:
                raw, scope, path = self.constants[key]
                self.used.add(path)
                self.cache[key] = self.value(raw, scope)
            return '(' + str(self.cache[key]) + ')'

        expression = re.sub(r'\[([^]]+)\]', substitute, expression)
        units = dict(m=1., cm=.01, mm=.001, um=1e-6, nm=1e-9, fm=1e-15,
                     deg=math.pi/180., rad=1., pi=math.pi, sqrt=math.sqrt,
                     sin=math.sin, cos=math.cos, tan=math.tan, atan=math.atan,
                     acos=math.acos, asin=math.asin, abs=abs)
        return float(eval(expression, {'__builtins__': {}}, units))

    def half_polygon(self, key):
        element, namespace, path = self.solids[key]
        self.used.add(path)
        if _tag(element) == 'Tubs':
            dz, low, high = (self.value(element.attrib[name], namespace)
                             for name in ('dz', 'rMin', 'rMax'))
            return np.array([(0., low), (dz, low), (dz, high), (0., high)])
        sections = np.array([[self.value(child.attrib[name], namespace)
                              for name in ('z', 'rMin', 'rMax')]
                             for child in element if _tag(child) == 'ZSection'])
        positive = sections[sections[:, 0] >= 0].tolist()
        # The XML is symmetric and commonly jumps from a negative section to a
        # positive section without an explicit z=0 cross-section.
        if not len(positive) or positive[0][0] > 0:
            negative = sections[sections[:, 0] < 0]
            if not len(positive) or not len(negative):
                raise ValueError('Envelope does not span z=0: ' + key)
            lower, upper = negative[-1], np.array(positive[0])
            zero = lower + (upper-lower)*(-lower[0])/(upper[0]-lower[0])
            zero[0] = 0.
            positive.insert(0, zero.tolist())
        positive = np.asarray(positive)
        return np.concatenate([positive[:, [0, 2]], positive[::-1][:, [0, 1]]])


@lru_cache(maxsize=2)
def detector_geometry(source=str(CMSSW_SRC)):
    """Return positive-z XML envelope polygons, their sources and checksums."""
    geometry = _GeometryXML(Path(source))
    shapes = [
        ('Muon system envelope', 'muonBase:MUON', '#e2e7ed', '#99a3af'),
        ('Calorimeter envelope', 'caloBase:CALO', '#ead7b4', '#b7986f'),
        ('ECAL envelope', 'eregalgo:ECAL', '#f7e6a3', '#b69e56'),
        ('Tracker envelope', 'tracker:Tracker', '#dcebe5', '#8da99b'),
        ('Solenoid envelope', 'mgnt:MGNT_0', '#b7c1cc', '#7d8b9a'),
    ]
    result = [dict(label=label, polygon=geometry.half_polygon(key),
                   facecolor=face, edgecolor=edge) for label, key, face, edge in shapes]
    tracker_z = geometry.value('[TrackBeamZ2]', 'cms')
    tracker_r = geometry.value('[TrackCalorR]', 'cms')
    sources = {str(path.relative_to(geometry.source)):
               hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(geometry.used)}
    return result, (tracker_z, tracker_r), sources


def _truth(series):
    return series.astype(str).str.strip().str.lower().isin(('true', '1', '1.0', 'yes'))


def prepare_points(points, position_unit):
    """Validate point definitions and exclude missing/failed positions."""
    if position_unit not in UNIT_TO_M:
        raise ValueError('Explicit position_unit must be m, cm or mm.')
    frame = pd.DataFrame(points).copy()
    missing = set(POINT_COLUMNS)-set(frame)
    if missing:
        raise ValueError('Missing point columns: ' + ', '.join(sorted(missing)))
    frame['role'] = frame.role.astype(str).str.lower()
    frame['kind'] = frame.kind.astype(str).str.lower()
    if not frame.role.isin(ROLE_STYLES).all() or not frame.kind.isin(['truth', 'reco']).all():
        raise ValueError('role must be mu/egm and kind must be truth/reco.')
    valid = _truth(frame.valid) if 'valid' in frame else pd.Series(True, index=frame.index)
    if 'matched' in frame:
        valid &= ~frame.kind.eq('truth') | _truth(frame.matched)
    if 'fit_valid' in frame:
        valid &= ~frame.kind.eq('reco') | _truth(frame.fit_valid)
    values = frame[['x', 'y', 'z']].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    finite = np.isfinite(values).all(axis=1)
    if (valid & frame.kind.eq('reco') & frame.role.eq('egm')).any():
        raise ValueError('Current inputs have no EGM fitted vertex XYZ; do not supply track reference points.')
    records = []
    for (kind, role), group in frame.groupby(['kind', 'role'], sort=True):
        mask = frame.index.isin(group.index)
        records.append(dict(kind=kind, role=role, rows=len(group),
                            failed_or_unmatched=int((mask & ~valid).sum()),
                            invalid_coordinates=int((mask & valid & ~finite).sum()),
                            displayed_points=int((mask & valid & finite).sum())))
    frame = frame.loc[valid & finite].copy()
    xyz = values[np.asarray(valid & finite)] * UNIT_TO_M[position_unit]
    frame['r_m'] = np.hypot(xyz[:, 0], xyz[:, 1])
    frame['abs_z_m'] = np.abs(xyz[:, 2])
    return frame, pd.DataFrame(records)


def _event_summary(events, metadata):
    if events is None:
        return {key: metadata.get(key) for key in ('n_selected_events', 'sumw', 'sumw2')}
    events = pd.DataFrame(events)
    if 'event_uid' not in events or not events.event_uid.is_unique:
        raise ValueError('Event table must contain exactly one row per unique event_uid.')
    weight_column = 'event_weight' if 'event_weight' in events else 'weight'
    if weight_column not in events:
        raise ValueError('Event table needs event_weight (or weight).')
    weights = pd.to_numeric(events[weight_column], errors='raise').to_numpy(float)
    if not np.isfinite(weights).all():
        raise ValueError('Event weights must be finite.')
    return dict(n_selected_events=len(events), sumw=float(weights.sum()),
                sumw2=float(np.square(weights).sum()))


def _draw_detector(ax, shapes, zoom=False):
    for shape in shapes:
        ax.add_patch(Polygon(shape['polygon'], closed=True, facecolor=shape['facecolor'],
                             edgecolor=shape['edgecolor'], alpha=.45 if not zoom else .27,
                             linewidth=.8, zorder=0))
    if not zoom:
        labels = [('Tracker', (.85, .68)), ('ECAL', (1.55, 1.49)),
                  ('Calorimeters', (1.4, 2.38)), ('Solenoid', (4.4, 3.39)),
                  ('Muon system', (3.3, 7.3))]
        for label, (z, r) in labels:
            ax.text(z, r, label, color='#596471', fontsize=9, ha='center',
                    va='center', zorder=1)
    ax.set_axisbelow(True)
    ax.grid(alpha=.18, linewidth=.6)
    ax.tick_params(direction='in', top=True, right=True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#414950')


def make_vertex_figure(points, events=None, metadata=None, *, position_unit=None,
                       zoom_limits_m=None, geometry_source=str(CMSSW_SRC)):
    """Return (Figure, audit_dict) without creating notebook or artifact files.

    Required point columns: event_uid, sample, role(mu/egm), kind(truth/reco),
    x, y, z. Optional valid, matched and fit_valid flags exclude failed rows.
    position_unit is explicit; no unit is inferred from ROOT branch names.
    metadata.complete must be True for a completed extraction; otherwise the
    title marks the figure as a partial extraction. Synthetic previews require
    metadata.synthetic=True and receive a large watermark.
    """
    metadata = dict(metadata or {})
    position_unit = position_unit or metadata.get('position_unit')
    displayed, audit = prepare_points(points, position_unit)
    all_points = pd.DataFrame(points)
    summary = _event_summary(events, metadata)
    shapes, tracker_limits, geometry_sources = detector_geometry(geometry_source)
    zoom_limits = tuple(zoom_limits_m or tracker_limits)
    if len(zoom_limits) != 2 or not np.isfinite(zoom_limits).all() or min(zoom_limits) <= 0:
        raise ValueError('zoom_limits_m must be positive (max_abs_z, max_r).')
    if displayed.empty and summary.get('n_selected_events') is None:
        raise ValueError('An empty extraction needs an explicit selected-event count.')
    samples = sorted(all_points['sample'].dropna().astype(str).unique())
    colors = {sample: plt.get_cmap('tab10')(i % 10) for i, sample in enumerate(samples)}
    with plt.rc_context({'font.size': 11, 'axes.labelsize': 11, 'axes.titlesize': 12,
                         'figure.titlesize': 14}):
        fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.8), layout='constrained')
        fig.get_layout_engine().set(rect=(0, .17, 1, .70), h_pad=.08, w_pad=.09)
        for row, kind in enumerate(('truth', 'reco')):
            subset = displayed.loc[displayed.kind.eq(kind)]
            for column, ax in enumerate(axes[row]):
                zoom = bool(column)
                _draw_detector(ax, shapes, zoom)
                for (sample, role), group in subset.groupby(['sample', 'role'], sort=True):
                    marker, _ = ROLE_STYLES[role]
                    ax.scatter(group.abs_z_m, group.r_m, s=42 if zoom else 32,
                               marker=marker, color=colors[str(sample)], alpha=.86,
                               edgecolors='white', linewidths=.4, zorder=4)
                max_z, max_r = zoom_limits if zoom else (15., 10.)
                ax.set(xlim=(0, max_z), ylim=(0, max_r),
                       xlabel=r'$|z|$ [m]', ylabel=r'$r=\sqrt{x^2+y^2}$ [m]')
                ax.set_box_aspect(.72)
                title = ('Matched gen-particle production positions' if kind == 'truth'
                         else r'Valid reconstructed $\mu$-pair vertices')
                ax.set_title(title + (' — tracker zoom' if zoom else ' — CMS overview'))
                inside = (subset.abs_z_m <= max_z) & (subset.r_m <= max_r)
                counts = [f'{ROLE_STYLES[role][1]}: {int(subset.role.eq(role).sum())}'
                          for role in ROLE_STYLES if kind == 'truth' or role == 'mu']
                status = audit.loc[audit.kind.eq(kind)] if len(audit) else audit
                failed = int(status.failed_or_unmatched.sum()) if len(status) else 0
                invalid = int(status.invalid_coordinates.sum()) if len(status) else 0
                counts += [f'Shown here: {int(inside.sum())}/{len(subset)} points',
                           f'Failed/unmatched: {failed}; invalid XYZ: {invalid}']
                ax.text(.98, .97, '\n'.join(counts), ha='right', va='top',
                        transform=ax.transAxes, fontsize=9,
                        bbox=dict(facecolor='white', edgecolor='#cbd0d5', alpha=.94))
                if subset.empty:
                    ax.text(.5, .48, 'No valid positions in this extraction',
                            transform=ax.transAxes, ha='center', color='#6b7280')
                if kind == 'reco':
                    ax.text(.98, .04, 'EGM fitted vertex XYZ unavailable',
                            transform=ax.transAxes, ha='right', color='#6b7280', fontsize=9)
        selection = metadata.get('selection_text', DEFAULT_SELECTION)
        coverage = '' if metadata.get('complete', False) else 'PARTIAL EXTRACTION — '
        if metadata.get('synthetic', False):
            coverage = 'SYNTHETIC LAYOUT TEST — '
            fig.text(.5, .50, 'SYNTHETIC TEST — NOT MC DATA', ha='center', va='center',
                     rotation=20, fontsize=29, weight='bold', color='#c43b3b', alpha=.3)
        title = metadata.get('title', 'Nominal A background MC')
        fig.text(.5, .985, coverage + title + '\n' + selection,
                 ha='center', va='top', fontsize=14, linespacing=1.35)
        sample_handles = [Line2D([], [], marker='s', ls='', color=colors[sample],
                                 label=sample, markersize=7) for sample in samples]
        role_handles = [Line2D([], [], marker=marker, ls='', color='#374151',
                               label=label, markersize=7) for marker, label in ROLE_STYLES.values()]
        handles = sample_handles + role_handles
        if handles:
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .081),
                       ncol=min(4, len(handles)), frameon=False, fontsize=9)
        event_text = 'Point counts are particles / fitted pairs, not event yields.'
        if summary.get('sumw') is not None and summary.get('sumw2') is not None:
            count = summary.get('n_selected_events')
            prefix = f'{int(count)} selected MC events; ' if count is not None else ''
            event_text = (prefix + f'event yield = {summary["sumw"]:.4g} ± '
                          f'{np.sqrt(summary["sumw2"]):.4g} (MC statistics). ' + event_text)
        fig.text(.5, .064, event_text, ha='center', fontsize=9)
        fig.text(.5, .043, 'Truth positions are generator production points; detector-material '
                 'secondaries are not fully represented.', ha='center', fontsize=9, color='#596471')
        fig.text(.5, .023, 'CMS Run-2 XML envelopes; no material-budget model. '
                 '±z folded; φ structure omitted.', ha='center', fontsize=9, color='#596471')
    result = dict(position_unit=position_unit, event_summary=summary,
                  point_audit=audit.to_dict('records'), displayed_points=len(displayed),
                  zoom_limits_m=list(zoom_limits), geometry_xml_sha256=geometry_sources,
                  extraction_complete=bool(metadata.get('complete', False)),
                  synthetic=bool(metadata.get('synthetic', False)))
    return fig, result


def write_plot(points, png_path, events=None, metadata=None, **kwargs):
    """Write one PNG and return its audit metadata; no PDF/SVG is created."""
    path = Path(png_path)
    if path.suffix.lower() != '.png':
        raise ValueError('Only PNG output is supported.')
    figure, audit = make_vertex_figure(points, events, metadata, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(figure)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('points_csv', type=Path)
    parser.add_argument('output_png', type=Path)
    parser.add_argument('--events-csv', type=Path)
    parser.add_argument('--metadata-json', type=Path)
    parser.add_argument('--position-unit', choices=UNIT_TO_M)
    parser.add_argument('--zoom-z-m', type=float)
    parser.add_argument('--zoom-r-m', type=float)
    parser.add_argument('--audit-json', type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata_json.read_text()) if args.metadata_json else {}
    if (args.zoom_z_m is None) != (args.zoom_r_m is None):
        parser.error('Provide both --zoom-z-m and --zoom-r-m.')
    zoom = (args.zoom_z_m, args.zoom_r_m) if args.zoom_z_m is not None else None
    audit = write_plot(pd.read_csv(args.points_csv), args.output_png,
                       pd.read_csv(args.events_csv) if args.events_csv else None, metadata,
                       position_unit=args.position_unit, zoom_limits_m=zoom)
    if args.audit_json:
        args.audit_json.write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output_png), displayed_points=audit['displayed_points'],
                          event_summary=audit['event_summary']), indent=2))


REGION_COLORS = {'A': '#D55E00', 'B': '#0072B2', 'C': '#009E73', 'D': '#CC79A7'}
FIT_COLLECTIONS = {
    'PatMuonVertex': ('o', 'PF–PF'),
    'PatDSAMuonVertex': ('s', 'PF–DSA'),
    'DSAMuonVertex': ('^', 'DSA–DSA'),
}
VERTEX_PRODUCER_SOURCE = ('https://raw.githubusercontent.com/kerstinlovisa/LLPNanoAOD/main/'
                          'LLPnanoAOD/plugins/MuonVertexTableProducer.cc')


def prepare_reco_region_points(points, events, position_unit):
    """Keep valid muon-pair fits and unique selected-event denominators separate."""
    if position_unit not in UNIT_TO_M:
        raise ValueError('Explicit position_unit must be m, cm or mm.')
    frame = pd.DataFrame(points).copy().reset_index(drop=True)
    event_frame = pd.DataFrame(events).copy().reset_index(drop=True)
    required = {'event_uid', 'sample', 'region', 'x', 'y', 'z'}
    if required-set(frame):
        raise ValueError('Missing point columns: ' + ', '.join(sorted(required-set(frame))))
    if not {'event_uid', 'sample', 'region'}.issubset(event_frame):
        raise ValueError('Selected-event table requires event_uid, sample and region, including events without valid fits.')
    if not event_frame.event_uid.is_unique or event_frame.event_uid.isna().any():
        raise ValueError('Selected-event table must have exactly one row per nonmissing event_uid.')
    if 'valid' not in frame and 'fit_valid' not in frame:
        raise ValueError('Point rows require an explicit valid or fit_valid flag.')
    for table in (frame, event_frame):
        table['region'] = table.region.astype(str).str.strip().str.upper()
        if not table.region.isin([*REGION_COLORS, 'BUFFER']).all():
            raise ValueError('Regions must be A/B/C/D or buffer.')
    reference = event_frame.set_index('event_uid')
    if not frame.event_uid.isin(reference.index).all():
        raise ValueError('Every point must refer to an event in the selected-event table.')
    for field in ('sample', 'region'):
        expected = reference[field].reindex(frame.event_uid).to_numpy()
        if not (frame[field].to_numpy() == expected).all():
            raise ValueError('Point and event tables disagree about ' + field + '.')
    valid = pd.Series(True, index=frame.index)
    for field in ('valid', 'fit_valid'):
        if field in frame:
            valid &= _truth(frame[field])
    xyz = frame[['x', 'y', 'z']].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    finite = np.isfinite(xyz).all(axis=1)
    display_mask = np.asarray(valid & finite & ~frame.region.eq('BUFFER'))
    displayed = frame.loc[display_mask].copy()
    positions = xyz[display_mask]*UNIT_TO_M[position_unit]
    displayed['r_m'] = np.hypot(positions[:, 0], positions[:, 1])
    displayed['abs_z_m'] = np.abs(positions[:, 2])
    if 'fit_collection' not in displayed:
        displayed['fit_collection'] = 'Muon-pair fit'
    displayed['fit_collection'] = displayed.fit_collection.fillna('Muon-pair fit').astype(str)
    stats = []
    for region in [*REGION_COLORS, 'BUFFER']:
        event_rows = event_frame.loc[event_frame.region.eq(region)]
        point_rows = frame.region.eq(region)
        shown = displayed.loc[displayed.region.eq(region)]
        valid_event_count = shown.event_uid.nunique()
        associated_event_count = frame.loc[point_rows, 'event_uid'].nunique()
        stats.append(dict(region=region, selected_events=len(event_rows),
                          displayed_vertices=len(shown), events_with_valid_vertices=valid_event_count,
                          events_with_associated_stored_vertex=associated_event_count,
                          events_without_associated_stored_vertex=(len(event_rows)-associated_event_count
                                                                  if region != 'BUFFER' else None),
                          events_without_valid_vertex=(len(event_rows)-valid_event_count
                                                       if region != 'BUFFER' else None),
                          invalid_fit_flag_rows=int((point_rows & ~valid).sum()),
                          invalid_xyz_rows=int((point_rows & valid & ~finite).sum()),
                          buffer_valid_vertex_rows_excluded=(int((point_rows & valid & finite).sum())
                                                             if region == 'BUFFER' else 0)))
    return displayed, event_frame, pd.DataFrame(stats)


def make_reco_region_figure(points, events, metadata=None, *, position_unit=None,
                            zoom_limits_m=None, geometry_source=str(CMSSW_SRC)):
    """Return a reco-only ABCD overview/zoom figure and auditable counts.

    Points need event_uid, sample, region, x/y/z, valid or fit_valid; optional
    fit_collection selects marker shape. All selected events, including events
    lacking a valid fit, belong in the unique-event table. Buffer events are
    counted but no buffer vertex is drawn. Multiple fits never multiply event
    counts or event weights. Baseline validation defaults to False.
    """
    metadata = dict(metadata or {})
    position_unit = position_unit or metadata.get('position_unit')
    displayed, event_frame, stats = prepare_reco_region_points(points, events, position_unit)
    shapes, tracker_limits, geometry_sources = detector_geometry(geometry_source)
    limits = tuple(zoom_limits_m or tracker_limits)
    if len(limits) != 2 or not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError('zoom_limits_m must be positive (max_abs_z, max_r).')
    outside_by_panel = {}
    event_weights = None
    if 'event_weight' in event_frame or 'weight' in event_frame:
        selected_events = event_frame.loc[~event_frame.region.eq('BUFFER')]
        event_weights = _event_summary(selected_events, {})
    with plt.rc_context({'font.size': 11, 'axes.labelsize': 11, 'axes.titlesize': 12}):
        fig, axes = plt.subplots(1, 2, figsize=(15.2, 8.1), layout='constrained')
        fig.get_layout_engine().set(rect=(0, .25, 1, .53), h_pad=.08, w_pad=.10)
        for column, ax in enumerate(axes):
            zoom = bool(column)
            _draw_detector(ax, shapes, zoom=zoom)
            for (region, collection), group in displayed.groupby(['region', 'fit_collection'], sort=True):
                marker = FIT_COLLECTIONS.get(collection, ('o', collection))[0]
                ax.scatter(group.abs_z_m, group.r_m, s=48 if zoom else 38,
                           marker=marker, color=REGION_COLORS[region], alpha=.84,
                           edgecolors='white', linewidths=.45, zorder=4)
            max_z, max_r = limits if zoom else (15., 10.)
            ax.set(xlim=(0, max_z), ylim=(0, max_r), xlabel=r'$|z|$ [m]',
                   ylabel=r'$r=\sqrt{x^2+y^2}$ [m]',
                   title=('Central tracker zoom' if max_z < tracker_limits[0] else 'Tracker zoom')
                         if zoom else 'CMS detector overview')
            ax.set_box_aspect(.72)
            inside = displayed.abs_z_m.le(max_z) & displayed.r_m.le(max_r)
            outside = len(displayed)-int(inside.sum())
            outside_by_panel['tracker_zoom' if zoom else 'cms_overview'] = outside
            nonbuffer_stats = stats.loc[~stats.region.eq('BUFFER')]
            excluded_flags = int(nonbuffer_stats.invalid_fit_flag_rows.sum())
            excluded_xyz = int(nonbuffer_stats.invalid_xyz_rows.sum())
            ax.text(.98, .97, f'Within axes: {int(inside.sum())}/{len(displayed)} valid vertices'
                    + f'\nOutside axes: {outside}'
                    + f'\nExcluded rows: flag {excluded_flags} / XYZ {excluded_xyz}',
                    transform=ax.transAxes, ha='right', va='top',
                    fontsize=9, bbox=dict(facecolor='white', edgecolor='#cbd0d5', alpha=.94))
            if displayed.empty:
                ax.text(.5, .45, 'No valid muon-pair vertices in this extraction',
                        transform=ax.transAxes, ha='center', color='#6b7280')
        validated = bool(metadata.get('baseline_validated', False))
        preview = bool(metadata.get('preview', not validated))
        status = ('MC SUBSAMPLE TEST — not the notebook-02 nominal/VR sample'
                  if not validated else ('PREVIEW' if preview else ''))
        if metadata.get('synthetic', False):
            status = 'SYNTHETIC LAYOUT TEST — NOT MC DATA'
            fig.text(.5, .49, 'SYNTHETIC TEST — NOT MC DATA', ha='center', va='center',
                     rotation=17, fontsize=27, weight='bold', color='#c43b3b', alpha=.3)
        title = metadata.get('title', 'Background MC reconstructed muon-pair vertices · ABCD grouping')
        fig.text(.5, .985, title, ha='center', va='top', fontsize=15, weight='medium')
        fig.text(.5, .945, status, ha='center', va='top', fontsize=12,
                 color='#955315' if not validated else '#374151')
        selection = metadata.get('selection_text', 'Selection definition not supplied')
        fig.text(.5, .905, selection, ha='center', va='top', fontsize=10.5)
        coverage = metadata.get('coverage_text', metadata.get('sample_scope', 'Extraction coverage not supplied'))
        fig.text(.5, .872, str(coverage), ha='center', va='top', fontsize=10, color='#596471')
        counts = stats.set_index('region')
        handles = [Line2D([], [], ls='', marker='o', color=REGION_COLORS[region], markersize=8,
                          label=(f'{region}: {int(counts.loc[region,"selected_events"])} '
                                 + ('sampled event' if counts.loc[region,'selected_events'] == 1 else 'sampled events')
                                 + f', {int(counts.loc[region,"displayed_vertices"])} '
                                 + ('fit' if counts.loc[region,'displayed_vertices'] == 1 else 'fits')))
                   for region in REGION_COLORS]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .196),
                   ncol=4, frameon=False, fontsize=10)
        fit_handles = [Line2D([], [], ls='', marker=FIT_COLLECTIONS.get(name, ('o', name))[0],
                              color='#4b5563', markersize=6,
                              label=FIT_COLLECTIONS.get(name, ('o', name))[1])
                       for name in sorted(displayed.fit_collection.unique())]
        if fit_handles:
            fig.legend(handles=fit_handles, loc='lower center', bbox_to_anchor=(.5, .166),
                       ncol=min(3, len(fit_handles)), frameon=False, fontsize=9)
        unavailable = '; '.join(f'{region}: {int(counts.loc[region,"events_without_associated_stored_vertex"])}'
                                for region in REGION_COLORS)
        buffer_count = int(counts.loc['BUFFER', 'selected_events'])
        fig.text(.5, .144, 'No associated stored vertex — ' + unavailable
                 + f'.  Buffer: {buffer_count} '
                 + ('event' if buffer_count == 1 else 'events') + ' (not plotted).',
                 ha='center', fontsize=9)
        pair_text = 'Each point is one valid muon-pair fit; multiple pairs may belong to the same event.'
        if metadata.get('show_event_weights', False) and event_weights is not None:
            pair_text += (f'  Unique-event Σw = {event_weights["sumw"]:.4g}'
                          + f' ± {np.sqrt(event_weights["sumw2"]):.4g}.')
        fig.text(.5, .117, pair_text, ha='center', fontsize=9)
        fig.text(.5, .089, metadata.get('fit_quality_text',
                 'Valid fits linked to selected μ-LJ constituent indices; no additional fit-quality cut.'),
                 ha='center', fontsize=9, color='#596471')
        fig.text(.5, .062, 'Reconstructed fit positions do not identify particle production '
                 'or detector-material interaction locations.', ha='center', fontsize=9, color='#596471')
        fig.text(.5, .035, 'CMS Run-2 XML envelopes; no material-budget model. '
                 '±z folded; φ structure omitted.', ha='center', fontsize=9, color='#596471')
    event_counts = stats.astype(object).where(pd.notna(stats), None).to_dict('records')
    result = dict(position_unit=position_unit, event_counts=event_counts,
                  unique_event_weight_summary=event_weights,
                  displayed_vertices=len(displayed), outside_axes=outside_by_panel,
                  zoom_limits_m=list(limits), geometry_xml_sha256=geometry_sources,
                  baseline_validated=validated, preview=preview,
                  synthetic=bool(metadata.get('synthetic', False)),
                  coordinate_unit_producer_source=metadata.get('coordinate_unit_producer_source',
                                                               VERTEX_PRODUCER_SOURCE),
                  selection_text=selection, coverage_text=str(coverage))
    return fig, result


def write_reco_region_plot(points, png_path, events, metadata=None, **kwargs):
    """Save one reco-only ABCD PNG; keep audit metadata in the return value."""
    path = Path(png_path)
    if path.suffix.lower() != '.png':
        raise ValueError('Only PNG output is supported.')
    figure, audit = make_reco_region_figure(points, events, metadata, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(figure)
    return audit


if __name__ == '__main__':
    main()
