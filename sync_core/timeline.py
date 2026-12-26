from dataclasses import dataclass,field
from fractions import Fraction
from decimal import Decimal,localcontext

class SyncError(Exception):
    def __init__(self,message,status='BLOCKED'):
        super().__init__(message);self.status=status

def rational(value):
    try:return value if isinstance(value,Fraction) else Fraction(str(value))
    except (ValueError,ZeroDivisionError) as exc:raise SyncError(f'Invalid rational number: {value}') from exc

def nearest(value):
    value=rational(value);q,r=divmod(value.numerator,value.denominator)
    return q+(2*r>=value.denominator)

def decimal(value,places=12):
    f=rational(value)
    with localcontext() as c:
        c.prec=max(50,places+20);return format(Decimal(f.numerator)/Decimal(f.denominator),f'.{places}f')

@dataclass(frozen=True)
class Timeline:
    scale:Fraction
    offset:Fraction=Fraction(0)
    def __post_init__(self):
        object.__setattr__(self,'scale',rational(self.scale));object.__setattr__(self,'offset',rational(self.offset))
        if self.scale<=0:raise SyncError('Scale must be positive')
    def scale_at(self,time):return self.scale
    def exact(self,time):return rational(time)*self.scale+self.offset
    def quantize(self,time,units,*,floor=False,maximum=None):
        t=self.exact(time)*units
        if t<0 or maximum is not None and t>maximum:raise SyncError(f'Unsafe transformed time {time} -> {t}/{units}; no clamp/modulo')
        q=t.numerator//t.denominator if floor else nearest(t)
        if maximum is not None and q>maximum:raise SyncError('Quantized timestamp overflow')
        return q
    def json(self):return dict(type='affine',scale=str(self.scale),scale_decimal=decimal(self.scale,15),offset_seconds=str(self.offset),offset_ms=decimal(self.offset*1000,12))

@dataclass(frozen=True)
class TimelineSegment:
    start:Fraction
    end:Fraction|None
    scale:Fraction
    offset:Fraction
    note:str=''
    def __post_init__(self):
        object.__setattr__(self,'start',rational(self.start))
        object.__setattr__(self,'end',None if self.end is None else rational(self.end))
        object.__setattr__(self,'scale',rational(self.scale))
        object.__setattr__(self,'offset',rational(self.offset))
        if self.scale<=0:raise SyncError('Segment scale must be positive')
        if self.end is not None and self.end<=self.start:raise SyncError('Segment end must exceed start')
    def exact(self,time):return rational(time)*self.scale+self.offset

class PiecewiseTimeline:
    """Verified piecewise affine timeline mapping for multi-cut / theatrical-vs-extended releases.
    Enforces non-overlapping ordered segments and non-reversing boundaries across transitions.
    """
    def __init__(self,segments):
        if not segments:raise SyncError('PiecewiseTimeline requires at least one segment')
        segs=[]
        for s in segments:
            if isinstance(s,TimelineSegment):segs.append(s)
            else:
                off=rational(s['offset_sec']) if 'offset_sec' in s else rational(s.get('offset_ms',0))/1000
                segs.append(TimelineSegment(s.get('start_sec',0),s.get('end_sec'),s.get('scale',1),off,str(s.get('note',''))))
        segs.sort(key=lambda x:x.start)
        for a,b in zip(segs,segs[1:]):
            if a.end is None or a.end>b.start:raise SyncError(f'Overlapping/open piecewise segments: {a.start}..{a.end} vs {b.start}')
            if a.exact(a.end)>b.exact(b.start):raise SyncError(f'Piecewise boundary at {a.end}s reverses target timeline ({float(a.exact(a.end)):.3f}s > {float(b.exact(b.start)):.3f}s)')
        self.segments=tuple(segs)
        self.scale=self.segments[0].scale
        self.offset=self.segments[0].offset
    def segment_for(self,time):
        t=rational(time)
        for i,seg in enumerate(self.segments):
            if t<seg.start:
                if i==0:return seg
                raise SyncError(f'Timestamp {float(t):.3f}s falls inside an uncovered/deleted cut gap before {float(seg.start):.3f}s','REVIEW')
            if seg.end is None or t<seg.end or (i==len(self.segments)-1 and t==seg.end):
                return seg
        return self.segments[-1]
    def scale_at(self,time):return self.segment_for(time).scale
    def exact(self,time):
        t=rational(time);return self.segment_for(t).exact(t)
    def quantize(self,time,units,*,floor=False,maximum=None):
        t=self.exact(time)*units
        if t<0 or maximum is not None and t>maximum:raise SyncError(f'Unsafe piecewise transformed time {time} -> {t}/{units}; no clamp/modulo')
        q=t.numerator//t.denominator if floor else nearest(t)
        if maximum is not None and q>maximum:raise SyncError('Quantized piecewise timestamp overflow')
        return q
    def json(self):
        return dict(
            type='piecewise',
            segment_count=len(self.segments),
            segments=[dict(start_sec=str(s.start),end_sec=None if s.end is None else str(s.end),scale=str(s.scale),scale_decimal=decimal(s.scale,12),offset_seconds=str(s.offset),offset_ms=decimal(s.offset*1000,6),note=s.note) for s in self.segments],
        )

@dataclass
class Event:
    id:str
    start:Fraction
    end:Fraction|None
    text:str=''
    kind:str='dialogue'
    meta:dict=field(default_factory=dict)

STANDARD_RATES=(Fraction(24000,1001),Fraction(24),Fraction(25))
def speed_scale(source_fps,target_fps):
    s,t=rational(source_fps),rational(target_fps)
    if min(s,t)<=0:raise SyncError('Frame rates must be positive')
    return s/t
