import hashlib,struct
from fractions import Fraction
from collections import Counter
from pathlib import Path
from ..timeline import Event,SyncError
TYPES={0x14:'PDS',0x15:'ODS',0x16:'PCS',0x17:'WDS',0x80:'END'}
def segments(data):
    result=[];off=0
    while off<len(data):
        if off+13>len(data) or data[off:off+2]!=b'PG':raise SyncError(f'Invalid/truncated SUP header at {off}')
        pts,dts,kind,length=struct.unpack_from('>IIBH',data,off+2)
        if kind not in TYPES:raise SyncError(f'Unreviewed PGS segment type 0x{kind:02x}')
        if off+13+length>len(data):raise SyncError(f'Truncated SUP payload at {off}')
        result.append(dict(offset=off,pts=pts,dts=dts,kind=kind,length=length));off+=13+length
    return result

class PgsDocument:
    format='sup';units=90000
    def __init__(self,path):
        self.path=Path(path);self.raw=self.path.read_bytes();self.segments=segments(self.raw)
        if not self.segments:raise SyncError('Empty PGS')
        group=False
        for s in self.segments:
            if s['kind']==0x16:
                if group:raise SyncError('PCS before END')
                group=True
            elif not group:raise SyncError('PGS segment outside PCS/END display set')
            if s['kind']==0x80:group=False
        if group:raise SyncError('Unterminated display set')
        from .pgs_decode import parse
        try:self.raw_events,self.sets,self.metadata=parse(self.path)
        except (ValueError,IndexError,KeyError,struct.error) as exc:raise SyncError('Malformed PGS state/RLE: '+str(exc)) from exc
        if self.metadata['errors']:raise SyncError('PGS structure cannot be safely interpreted: '+repr(self.metadata['errors']))
        self.events=[Event(str(e['id']),Fraction(e['start'],90000),None if e['end'] is None else Fraction(e['end'],90000),kind='image',meta={'signature':e['signature'],'set_id':e['frame']['set_id']}) for e in self.raw_events]
    def plan(self,timeline):
        if self.metadata['wraps']:raise SyncError('PGS wrap unwrapped for analysis; conversion of multiple/ambiguous uint32 epochs requires review','REVIEW')
        if self.metadata['unknown_ends']:raise SyncError('PGS contains an unknown display end; do not invent a clear','REVIEW')
        zero=Counter(TYPES[s['kind']] for s in self.segments if not s['dts'] and s['pts']>0)
        all_zero=all(not s['dts'] for s in self.segments)
        if not all_zero and set(zero)-{'PDS','END'}:raise SyncError('Mixed zero DTS outside reviewed unset PDS/END pattern','REVIEW')
        data=bytearray(self.raw);checks=[]
        for s in self.segments:
            for key,delta in [('pts',2),('dts',6)]:
                old=s[key]
                if key=='dts' and not old:continue
                value=timeline.quantize(Fraction(old,90000),90000,maximum=2**32-1)
                struct.pack_into('>I',data,s['offset']+delta,value)
                checks.append((old,value))
        new=segments(data)
        sign=lambda n:(n>0)-(n<0)
        for a,b in zip(self.segments,new):
            if a['dts'] and sign(a['pts']-a['dts'])!=sign(b['pts']-b['dts']):raise SyncError('New PGS decode/display relation reversal')
        for a,b,c,d in zip(self.segments,self.segments[1:],new,new[1:]):
            for k in ['pts','dts']:
                if k=='dts' and (not a[k] or not b[k]):continue
                if sign(b[k]-a[k])!=sign(d[k]-c[k]):raise SyncError('PGS timestamp ordering/equality collapsed or reversed')
        return bytes(data),dict(zero_dts_preserved=sum(not s['dts'] for s in self.segments),pts_changed=len(self.segments),valid_dts_changed=sum(bool(s['dts']) for s in self.segments),all_zero_dts=all_zero)
    def verify(self,new,timeline,plan):
        if len(self.raw)!=len(new.raw) or len(self.segments)!=len(new.segments):raise SyncError('SUP length/segment count changed')
        canonical=hashlib.sha256();payload={k:hashlib.sha256() for k in TYPES};changed=0
        for a,b in zip(self.segments,new.segments):
            o=a['offset'];end=o+13+a['length']
            if any(a[k]!=b[k] for k in ['offset','kind','length']) or self.raw[o:o+2]!=new.raw[o:o+2] or self.raw[o+10:end]!=new.raw[o+10:end]:raise SyncError('PGS non-timestamp bytes differ')
            canonical.update(self.raw[o:o+2]+self.raw[o+10:end]);payload[a['kind']].update(self.raw[o+13:end])
            if b['pts']!=timeline.quantize(Fraction(a['pts'],90000),90000,maximum=2**32-1) or b['dts']!=(timeline.quantize(Fraction(a['dts'],90000),90000,maximum=2**32-1) if a['dts'] else 0):raise SyncError('PGS actual header violates formula/unset DTS')
            changed+=sum(x!=y for x,y in zip(self.raw[o+2:o+10],new.raw[o+2:o+10]))
        if len(self.raw_events)!=len(new.raw_events) or len(self.sets)!=len(new.sets):raise SyncError('PGS display count changed')
        duration_errors=[]
        for a,b in zip(self.raw_events,new.raw_events):
            if a['signature']!=b['signature'] or a['display_sets']!=b['display_sets'] or a['end_reason']!=b['end_reason']:raise SyncError('PGS image state/event order changed')
            for k in ['start','end']:
                if a[k] is None:
                    if b[k] is not None:raise SyncError('PGS invented unknown end')
                elif b[k]!=timeline.quantize(Fraction(a[k],90000),90000,maximum=2**32-1):raise SyncError('PGS visible start/end not transformed exactly')
            if b['end'] is not None:
                if b['end']<=b['start']:raise SyncError('PGS invalid new duration')
                duration_errors.append(abs(Fraction(b['end']-b['start'])-Fraction(a['end']-a['start'])*timeline.scale_at(Fraction(a['start'],90000))))
        for a,b in zip(self.sets,new.sets):
            if any(a[k]!=b[k] for k in ['visible','refs','windows','pal']) or b['pts']!=timeline.quantize(Fraction(a['pts'],90000),90000,maximum=2**32-1):raise SyncError('PGS display/clear invariant failed')
        return dict(non_time_bytes_identical=True,bytes=len(self.raw),segments=len(self.segments),types=dict(Counter(TYPES[s['kind']] for s in self.segments)),changed_timestamp_bytes=changed,
            non_time_sha256=canonical.hexdigest(),payload_sha256={TYPES[k]:v.hexdigest() for k,v in payload.items()},visible_events=len(self.events),clear_states=self.metadata['clear_sets'],display_sets=len(self.sets),
            max_duration_scale_error_ticks=str(max(duration_errors,default=Fraction(0))),**plan)
