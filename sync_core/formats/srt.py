import re
from fractions import Fraction
from ..timeline import Event,SyncError
from ..textio import TextSource,Edit,untouched_equal

TIME=re.compile(r'(\d{2,}):([0-5]\d):([0-5]\d)([,\.])(\d{3})')
LINE=re.compile(r'(?m)^(?P<lead>[ \t]*)(?P<s>\d{2,}:[0-5]\d:[0-5]\d[,\.]\d{3})(?P<arrow>[ \t]+-->[ \t]+)(?P<e>\d{2,}:[0-5]\d:[0-5]\d[,\.]\d{3})(?P<tail>[^\r\n]*)(?P<nl>\r?\n|\r|$)')
def parse_time(value):
    m=TIME.fullmatch(value)
    if not m:raise SyncError(f'Invalid SRT timestamp: {value}')
    h,mi,s,sep,ms=m.groups();return Fraction((int(h)*3600+int(mi)*60+int(s))*1000+int(ms),1000)
def format_time(ms,template):
    sep=',' if ',' in template else '.';width=len(template.split(':')[0]);h=ms//3600000
    return f'{h:0{width}d}:{ms//60000%60:02}:{ms//1000%60:02}{sep}{ms%1000:03}'

class SrtDocument:
    format='srt';units=1000
    def __init__(self,path,encoding=None):
        self.source=TextSource(path,encoding);self.path=self.source.path;self.events=[];self.spans=[]
        text=self.source.text
        # Block boundaries preserve byte content, indices, blank lines and timing-line settings.
        blocks=list(re.finditer(r'(?s)(?:\A|(?<=\n)\r?\n)(.*?)(?=\r?\n[ \t]*\r?\n|\Z)',text))
        timing=list(LINE.finditer(text))
        if not timing:raise SyncError('No valid SRT timing lines')
        indexed_headers=list(re.finditer(r'(?m)^\s*\d+[ \t]*\r?\n[^\r\n]*-->[^\r\n]*',text))
        if len(indexed_headers)!=len(timing):raise SyncError('Malformed/ambiguous indexed SRT timing line')
        for i,m in enumerate(timing):
            before=text[:m.start()].splitlines()
            if not before or not re.fullmatch(r'\s*\d+\s*',before[-1]):raise SyncError('SRT block missing numeric index')
            s,e=parse_time(m['s']),parse_time(m['e'])
            if e<=s:raise SyncError('SRT start must be less than end')
            end=timing[i+1].start() if i+1<len(timing) else len(text)
            body=text[m.end():end]
            # Remove only the separator/index of the following block for matching, never writing.
            if i+1<len(timing):body=re.sub(r'(?:\r?\n)+[ \t]*\d+[ \t]*(?:\r?\n)\Z','',body)
            self.events.append(Event(str(i+1),s,e,body.rstrip('\r\n'),meta={'index':before[-1]}));self.spans.append((m.span('s'),m.span('e'),m['s'],m['e']))
    def plan(self,timeline):
        edits=[]
        for event,(ss,es,st,et) in zip(self.events,self.spans):
            s,e=timeline.quantize(event.start,1000),timeline.quantize(event.end,1000)
            if e<=s:raise SyncError('SRT duration collapses after millisecond quantization')
            edits.extend([Edit(*ss,format_time(s,st),'event start'),Edit(*es,format_time(e,et),'event end')])
        return self.source.apply(edits),{'edits':edits,'quantization_seconds':'1/1000'}
    def verify(self,new,timeline,plan):
        if len(new.events)!=len(self.events):raise SyncError('SRT event count changed')
        oldsp=[Edit(*p,'','') for row in self.spans for p in row[:2]];newsp=[Edit(*p,'','') for row in new.spans for p in row[:2]]
        if not untouched_equal(self.source.text,new.source.text,oldsp,newsp):raise SyncError('SRT non-timestamp content changed')
        for a,b in zip(self.events,new.events):
            if b.start!=Fraction(timeline.quantize(a.start,1000),1000) or b.end!=Fraction(timeline.quantize(a.end,1000),1000):raise SyncError('Actual SRT timestamps do not follow formula')
            if a.text!=b.text or a.meta['index']!=b.meta['index']:raise SyncError('SRT content or index changed')
        if self.source.bom!=new.source.bom or self.source.encoding!=new.source.encoding:raise SyncError('SRT encoding/BOM changed')
        return dict(non_time_bytes_identical=True,event_count=len(self.events),encoding=self.source.encoding,bom_hex=self.source.bom.hex(),max_quantization_error_ms=.5,overlaps_preserved_within_quantization=True)
