"""Span-preserving ASS/SSA Events parser and temporal override grammar.
Line times floor to centiseconds globally. Explicit animation boundaries compensate
the start quantum; karaoke uses mapped cumulative boundaries, never per-syllable scaling.
"""
import re
from fractions import Fraction
from ..timeline import Event,SyncError,rational,nearest
from ..textio import TextSource,Edit,untouched_equal

STAMP=re.compile(r'(\d+):([0-5]\d):([0-5]\d)\.(\d{2})')
TIME_TAGS={'move','t','fad','fade','k','K','kf','ko','kt'}
FUNCTIONS={'move','t','fad','fade','pos','org','clip','iclip'}
NON_TIME={'pos','org','clip','iclip','fscx','fscy','fsp','fs','frx','fry','frz','fr','fax','fay','xbord','ybord','bord','xshad','yshad','shad','blur','be','pbo','alpha','1a','2a','3a','4a','1c','2c','3c','4c','c','fn','fe','an','a','b','i','u','s','q','p','r'}
NAMES=sorted(TIME_TAGS|NON_TIME,key=len,reverse=True)
def parse_stamp(value):
    m=STAMP.fullmatch(value.strip())
    if not m:raise SyncError(f'Invalid ASS/SSA timestamp {value!r}')
    h,mn,s,cs=map(int,m.groups());return Fraction((h*3600+mn*60+s)*100+cs,100)
def stamp(cs,template):
    stripped=template.strip();hwidth=len(stripped.split(':')[0]);body=f'{cs//360000:0{hwidth}d}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}'
    return template[:len(template)-len(template.lstrip())]+body+template[len(template.rstrip()):]
def split_args(text):
    depth=0;start=0;parts=[]
    for i,ch in enumerate(text):
        if ch=='(':depth+=1
        elif ch==')':
            depth-=1
            if depth<0:raise SyncError('Unbalanced override parentheses')
        elif ch==',' and depth==0:parts.append(text[start:i]);start=i+1
    if depth:raise SyncError('Unbalanced override parentheses')
    parts.append(text[start:]);return parts
def number(value):
    if not re.fullmatch(r'\s*[+-]?\d+(?:\.\d+)?\s*',value):raise SyncError(f'Unsupported timing number {value!r}')
    return rational(value.strip())
def integer(value):
    n=number(value)
    if n.denominator!=1:raise SyncError('ASS temporal parameters must be integral')
    return n.numerator
def tokens(text):
    result=[];i=0
    while i<len(text):
        if text[i]!='\\':
            j=text.find('\\',i);j=len(text) if j<0 else j;result.append(('literal',text[i:j],''));i=j;continue
        name=next((n for n in NAMES if text.startswith(n,i+1)),None)
        if name is None:raise SyncError('Unsupported override tag near '+text[i:i+48],'REVIEW')
        j=i+1+len(name)
        if name in FUNCTIONS:
            if j>=len(text) or text[j]!='(':raise SyncError('Missing parentheses for '+name,'REVIEW')
            depth=1;k=j+1
            while k<len(text) and depth:
                if text[k]=='(':depth+=1
                elif text[k]==')':depth-=1
                k+=1
            if depth:raise SyncError('Unbalanced '+name+' override')
            result.append((name,text[j+1:k-1],text[i:k]));i=k
        else:
            k=text.find('\\',j);k=len(text) if k<0 else k;value=text[j:k]
            if name not in ['fn','r']:
                pattern=r'\s*(?:&H[0-9A-Fa-f]+&?|[+-]?\d*(?:\.\d+)?)\s*'
                if not re.fullmatch(pattern,value):raise SyncError('Unrecognized override or parameter: '+text[i:k],'REVIEW')
            result.append((name,value,text[i:k]));i=k
    return result

class TemporalOverrides:
    def __init__(self,event,timeline=None,new_start=None):
        self.event=event;self.timeline=timeline;self.start=new_start
        self.delta=Fraction(0) if timeline is None else (timeline.exact(event.start)-new_start)*1000
        self.old_duration=(event.end-event.start)*1000;self.cursor=Fraction(0);self.newcursor=0;self.karaoke_started=False;self.records=[]
    def boundary(self,ms):
        value=number(str(ms)) if not isinstance(ms,Fraction) else ms
        if value<0:raise SyncError('Negative ASS animation boundary is not supported','REVIEW')
        return nearest(value*self.timeline.scale_at(self.event.start)+self.delta)
    def interval(self,t1,t2):
        if t1<0 or t2<t1:raise SyncError('Invalid ASS animation interval')
        a,b=self.boundary(t1),self.boundary(t2)
        if a<0 or b<a or t2>t1 and b==a:raise SyncError('ASS animation interval collapsed/reversed')
        return a,b
    def block(self,text,inside_transform=False):
        output=[];frozen=[]
        for name,value,raw in tokens(text):
            if name=='literal':output.append(value);frozen.append(('literal',value));continue
            if inside_transform and name in TIME_TAGS:raise SyncError('Nested temporal tag inside transform is not supported','REVIEW')
            if name not in TIME_TAGS:
                output.append(raw);frozen.append((name,value));continue
            args=split_args(value) if name in FUNCTIONS else []
            if name=='move':
                if len(args) not in [4,6]:raise SyncError('move requires four coordinates or four plus two times')
                for coordinate in args[:4]:number(coordinate)
                t1,t2=(Fraction(0),self.old_duration) if len(args)==4 or integer(args[4])==integer(args[5])==0 else (Fraction(integer(args[4])),Fraction(integer(args[5])))
                frozen.append(('move',tuple(args[:4])))
                if self.timeline:
                    a,b=self.interval(t1,t2);output.append('\\move('+','.join(args[:4]+[str(a),str(b)])+')');self.records.append(('move',str(t1),str(t2),a,b))
                else:output.append(raw)
            elif name=='t':
                if not 1<=len(args)<=4:raise SyncError('Invalid transform arity')
                payload=args[-1];accel='1';t1=Fraction(0);t2=self.old_duration
                if len(args)==2:accel=args[0];number(accel)
                elif len(args)>=3:
                    t1=Fraction(integer(args[0]));t2=Fraction(integer(args[1]))
                    if t2==0:t2=self.old_duration
                    if len(args)==4:accel=args[2];number(accel)
                if number(accel)<=0:raise SyncError('Transform acceleration must be positive')
                child,fp=self.block(payload,True);frozen.append(('t',accel.strip(),fp))
                if self.timeline:
                    a,b=self.interval(t1,t2);output.append('\\t('+','.join([str(a),str(b),accel,child])+')');self.records.append(('t',str(t1),str(t2),a,b))
                else:output.append(raw)
            elif name in ['fad','fade']:
                if name=='fad':
                    if len(args)!=2:raise SyncError('fad requires two durations')
                    fi,fo=map(integer,args)
                    if min(fi,fo)<0 or fi+fo>self.old_duration:raise SyncError('Overlapping/negative fad durations require review','REVIEW')
                    alpha=('255','0','255');times=[Fraction(0),Fraction(fi),self.old_duration-fo,self.old_duration]
                else:
                    if len(args)!=7:raise SyncError('fade requires three alpha and four times')
                    alpha=tuple(args[:3]);times=[Fraction(integer(x)) for x in args[3:]]
                    if any(not 0<=integer(x)<=255 for x in alpha):raise SyncError('Invalid fade alpha')
                if min(times)<0 or any(a>b for a,b in zip(times,times[1:])):raise SyncError('Invalid fade interval ordering')
                frozen.append(('fade',alpha))
                if self.timeline:
                    new=[self.boundary(x) for x in times]
                    for x,y,u,v in zip(times,times[1:],new,new[1:]):
                        if y>x and v<=u:raise SyncError('Fade interval collapses after millisecond quantization')
                    output.append('\\fade('+','.join(list(alpha)+list(map(str,new)))+')');self.records.append(('fade',list(map(str,times)),new))
                else:output.append(raw)
            elif name in ['k','K','kf','ko','kt']:
                amount=integer(value)
                if amount<0:raise SyncError('Negative karaoke duration/start')
                if name=='kt':
                    self.cursor=Fraction(amount)
                    if self.timeline:self.newcursor=nearest((self.cursor*10*self.timeline.scale_at(self.event.start)+self.delta)/10)
                    output.append('\\kt'+str(self.newcursor) if self.timeline else raw)
                else:
                    frozen.append(('karaoke',name))
                    start=self.cursor;end=start+amount
                    if self.timeline:
                        newstart=nearest((start*10*self.timeline.scale_at(self.event.start)+self.delta)/10);newend=nearest((end*10*self.timeline.scale_at(self.event.start)+self.delta)/10)
                        if newstart<0 or newend<newstart or amount and newend==newstart:raise SyncError('Karaoke boundary collapse')
                        if not self.karaoke_started and newstart!=self.newcursor:output.append('\\kt'+str(newstart))
                        elif self.karaoke_started and newstart!=self.newcursor:raise SyncError('Unexpected discontinuous karaoke cursor')
                        output.append('\\'+name+str(newend-newstart));self.newcursor=newend;self.records.append((name,str(start),str(end),newstart,newend))
                    else:output.append(raw)
                    self.cursor=end;self.karaoke_started=True
        return ''.join(output),tuple(frozen)
    def text(self,text):
        result=[];fingerprint=[];cursor=0
        for m in re.finditer(r'\{([^{}]*)\}',text):
            plain=text[cursor:m.start()]
            if '{' in plain or '}' in plain:raise SyncError('Unbalanced ASS override braces')
            block,fp=self.block(m[1]);result.extend([plain,'{'+block+'}']);fingerprint.extend([('text',plain),('override',fp)]);cursor=m.end()
        tail=text[cursor:]
        if '{' in tail or '}' in tail:raise SyncError('Unbalanced ASS override braces')
        result.append(tail);fingerprint.append(('text',tail));return ''.join(result),tuple(fingerprint)

def event_fields(body,n,text_index):
    if text_index is None:
        indices=[m.start() for m in re.finditer(',',body)]
        if len(indices)!=n-1:raise SyncError('ASS event field count mismatch')
    else:
        allcommas=[m.start() for m in re.finditer(',',body)]
        tail=n-text_index-1
        if len(allcommas)<n-1:raise SyncError('ASS event missing fields')
        indices=allcommas[:text_index]+(allcommas[-tail:] if tail else [])
    bounds=[-1]+indices+[len(body)];return [(bounds[i]+1,bounds[i+1]) for i in range(n)]

class AssDocument:
    units=100
    def __init__(self,path,encoding=None):
        self.source=TextSource(path,encoding);self.path=self.source.path;self.format=self.path.suffix.lower().lstrip('.');self.events=[];self.rows=[]
        section='';fields=None;position=0
        for line in self.source.text.splitlines(keepends=True):
            stripped=line.strip();low=stripped.lower()
            if low.startswith('[') and low.endswith(']'):section=low;fields=None
            elif section=='[script info]' and low.startswith('timer:'):
                if number(stripped.split(':',1)[1])!=100:raise SyncError('Non-100 Script Timer requires renderer-specific semantics','REVIEW')
            elif section=='[events]':
                match=re.match(r'([^:]+):([ \t]*)(.*?)(\r?\n|\r|$)',line)
                if match:
                    kind=match[1].strip().lower();body=match[3]
                    if kind=='format':
                        fields=[s.strip().lower() for s in body.split(',')]
                        if len(set(fields))!=len(fields) or not {'start','end','text'}<=set(fields):raise SyncError('ASS Events Format must uniquely define Start, End, Text')
                    elif kind in ['dialogue','comment']:
                        if not fields:raise SyncError('ASS/SSA Events Format is required; do not guess columns','REVIEW')
                        spans=event_fields(body,len(fields),fields.index('text'));values={k:body[a:b] for k,(a,b) in zip(fields,spans)}
                        start,end=parse_stamp(values['start']),parse_stamp(values['end'])
                        if end<=start:raise SyncError('ASS event duration must be positive')
                        if values.get('effect','').strip():raise SyncError(f'Unsupported Effect field at line {len(self.events)+1}: {values["effect"]}','REVIEW')
                        e=Event(str(len(self.events)+1),start,end,values['text'],kind)
                        try:_,fp=TemporalOverrides(e).text(e.text)
                        except SyncError as exc:raise SyncError(f'ASS/SSA event {e.id} ({start}..{end}): {exc}',exc.status) from exc
                        visible=re.sub(r'\{[^{}]*\}','',e.text).replace('\\N','\n').replace('\\n','\n').replace('\\h',' ')
                        if re.search(r'\\p\s*[1-9]',e.text):visible=''  # Drawings are preserved, not dialogue anchors.
                        e.meta=dict(visible_text=visible,fingerprint=fp,fields=fields)
                        base=position+match.start(3);self.rows.append(dict(spans={k:(base+a,base+b) for k,(a,b) in zip(fields,spans)},values=values));self.events.append(e)
                    elif kind not in ['format'] and kind and not kind.startswith(';'):raise SyncError('Unsupported timed ASS/SSA event type: '+kind,'REVIEW')
            position+=len(line)
        if not self.events:raise SyncError('No Dialogue or Comment events')
    def plan(self,timeline):
        edits=[];internal=[]
        for e,row in zip(self.events,self.rows):
            s,en=timeline.quantize(e.start,100,floor=True),timeline.quantize(e.end,100,floor=True)
            if en<=s:raise SyncError('ASS duration collapses after centisecond quantization')
            retimer=TemporalOverrides(e,timeline,Fraction(s,100))
            try:text,fp=retimer.text(e.text)
            except SyncError as exc:raise SyncError(f'ASS/SSA event {e.id} ({e.start}..{e.end}): {exc}',exc.status) from exc
            if fp!=e.meta['fingerprint']:raise SyncError('ASS non-time token fingerprint changed during plan')
            for key,value in [('start',stamp(s,row['values']['start'])),('end',stamp(en,row['values']['end'])),('text',text)]:
                if value!=row['values'][key]:edits.append(Edit(*row['spans'][key],value,'event '+key))
            internal.append(dict(event_id=e.id,records=retimer.records))
        return self.source.apply(edits),dict(edits=edits,internal=internal,quantization_seconds='1/100',line_quantization='floor globally; <10ms',relative_boundary_precision_ms=.5,karaoke_boundary_precision_ms=5)
    def verify(self,new,timeline,plan):
        if len(self.events)!=len(new.events):raise SyncError('ASS event count changed')
        olded=[Edit(*r['spans'][k],'','') for r in self.rows for k in ['start','end','text']];newed=[Edit(*r['spans'][k],'','') for r in new.rows for k in ['start','end','text']]
        if not untouched_equal(self.source.text,new.source.text,olded,newed):raise SyncError('ASS metadata/style/non-event fields changed')
        expected,_=self.plan(timeline)
        if expected!=new.source.raw:raise SyncError('Actual ASS output differs from deterministic temporal-token plan')
        for a,b in zip(self.events,new.events):
            if a.meta['fingerprint']!=b.meta['fingerprint']:raise SyncError('ASS visible text/non-time params changed')
            if b.start!=Fraction(timeline.quantize(a.start,100,floor=True),100) or b.end!=Fraction(timeline.quantize(a.end,100,floor=True),100):raise SyncError('Actual ASS event times violate formula')
        if self.source.bom!=new.source.bom or self.source.encoding!=new.source.encoding:raise SyncError('ASS encoding/BOM changed')
        return dict(protected_content_identical=True,event_count=len(self.events),styles_metadata_identical=True,visible_text_and_non_time_tokens_identical=True,internal_timing_verified=True,
            internal_boundaries=sum(len(r['records']) for r in plan['internal']),encoding=self.source.encoding,bom_hex=self.source.bom.hex(),line_quantization='floor <10ms',relative_boundary_quantization_ms=.5,karaoke_cumulative_quantization_ms=5,
            implicit_expansion='move/t full-line timing expanded; fad canonicalized to equivalent fade; initial kt inserted when needed for quantum compensation',renderer_player_acceptance='PENDING')
