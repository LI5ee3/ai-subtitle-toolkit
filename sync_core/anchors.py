import csv,re,unicodedata,bisect
from collections import Counter,defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from .timeline import rational,SyncError

@dataclass
class Anchor:
    id:str
    source:Fraction
    target:Fraction
    source_id:str=''
    reference_id:str=''
    evidence:str=''
    kind:str='dialogue'
    confidence:str='high'
    verified:bool=True

def load_csv(path,source=None,reference=None):
    result=[];hashes={}
    for r in csv.DictReader(Path(path).open(encoding='utf-8-sig',newline='')):
        if r.get('verified','').lower() not in ['true','1','yes']:continue
        if r.get('confidence','').lower() not in ['high','高'] or not r.get('evidence','').strip():raise SyncError('Verified anchors require high confidence and content evidence','REVIEW')
        from .textio import sha_file
        for key,doc in [('source_sha256',source),('reference_sha256',reference)]:
            if doc is not None and r.get(key):
                digest=hashes.setdefault(str(doc.path),None)
                if digest is None:digest=sha_file(doc.path);hashes[str(doc.path)]=digest
                if r[key].lower()!=digest.lower():raise SyncError('Reviewed anchors refer to different subtitle bytes; repeat content review','REVIEW')
        q=Anchor(r['id'],rational(r['source_seconds']),rational(r['target_seconds']),r.get('source_event_id',''),r.get('reference_event_id',''),r['evidence'],r.get('type','dialogue'))
        for doc,eid,t in [(source,q.source_id,q.source),(reference,q.reference_id,q.target)]:
            if doc is not None:
                events={e.id:e for e in doc.events}
                if eid not in events or events[eid].start!=t:raise SyncError('Anchor event/time does not match actual subtitle file: '+eid)
        result.append(q)
    return result

def normalize(text):
    # Matching only. Original text is never normalized for output.
    text=re.sub(r'<[^>]*>','',text);text=unicodedata.normalize('NFKC',text).casefold()
    return ''.join(c for c in text if c.isalnum())

def visible(event):
    return event.meta.get('visible_text',event.text)

def _extract_latin_subline(text):
    """Extract secondary Latin/English line(s) from bilingual cues (e.g., Chinese\\nEnglish) for matching."""
    lines=[ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if len(lines)<2:return ''
    cjk_re=re.compile(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]')
    lat_re=re.compile(r'[A-Za-z]')
    kept=[]
    for ln in lines:
        cjk=len(cjk_re.findall(ln));lat=len(lat_re.findall(ln))
        if lat>=4 and lat>cjk*2:kept.append(ln)
    return ' '.join(kept)

def _run_exact_match_pass(s,t,s_text_fn,t_text_fn,label):
    groups=[]
    for events,tfn in [(s,s_text_fn),(t,t_text_fn)]:
        g=defaultdict(list)
        for i in range(len(events)):
            for count in range(1,4):
                part=events[i:i+count]
                if len(part)!=count:continue
                if any(a.end is not None and b.start-a.end>2 for a,b in zip(part,part[1:])):continue
                key=normalize(''.join(tfn(e) for e in part))
                if len(key)>=12:g[key].append((i,count))
        groups.append(g)
    candidates=[]
    for key,v in groups[0].items():
        other=groups[1].get(key,[])
        if len(v)==len(other)==1:
            (i,n),(j,m)=v[0],other[0]
            candidates.append((i,j,n,m,key))
    sc=defaultdict(list);tc=defaultdict(list)
    for events,tfn,d in [(s,s_text_fn,sc),(t,t_text_fn,tc)]:
        for i in range(1,len(events)-1):
            k=tuple(normalize(tfn(events[j])) for j in [i-1,i,i+1]);d[k].append(i)
    for k,v in sc.items():
        if len(v)==len(tc.get(k,[]))==1 and sum(map(len,k))>=24:candidates.append((v[0],tc[k][0],1,1,k[1]))
    candidates.sort(key=lambda q:(q[0],q[2]+q[3],q[1]));dedup={}
    for q in candidates:dedup.setdefault(q[0],q)
    cc=list(dedup.values());tails=[];tailidx=[];previous=[]
    for i,q in enumerate(cc):
        k=bisect.bisect_left(tails,q[1]);previous.append(tailidx[k-1] if k else -1)
        if k==len(tails):tails.append(q[1]);tailidx.append(i)
        else:tails[k]=q[1];tailidx[k]=i
    chain=[];i=tailidx[-1] if tailidx else -1
    while i!=-1:chain.append(cc[i]);i=previous[i]
    chain.reverse();result=[];last_s=last_t=-1
    for i,j,n,m,key in chain:
        if i<=last_s or j<=last_t:continue
        a,b=s[i],t[j]
        result.append(Anchor(str(len(result)+1),a.start,b.start,a.id,b.id,f'{label}; source {n} cue(s), reference {m} cue(s): {s_text_fn(a)[:180]}'))
        last_s=i+n-1;last_t=j+m-1
    return result

def exact_text_matches(source,reference):
    s=[e for e in source.events if e.kind.lower() not in ['comment','image'] and normalize(visible(e))]
    t=[e for e in reference.events if e.kind.lower() not in ['comment','image'] and normalize(visible(e))]
    full=_run_exact_match_pass(s,t,visible,visible,'Unique exact normalized visible text with monotone context/sequence')
    if len(full)>=6:
        return full
    # Bilingual fallback: match Latin/English subline in bilingual source against monolingual English reference (or vice versa)
    s_bi=[e for e in s if normalize(_extract_latin_subline(visible(e)))]
    t_bi=[e for e in t if normalize(_extract_latin_subline(visible(e)))]
    best=full
    if len(s_bi)>=6:
        m1=_run_exact_match_pass(s_bi,t,lambda e:_extract_latin_subline(visible(e)),visible,'Bilingual secondary-line exact normalized match with monotone sequence')
        if len(m1)>len(best):best=m1
    if len(t_bi)>=6:
        m2=_run_exact_match_pass(s,t_bi,visible,lambda e:_extract_latin_subline(visible(e)),'Bilingual reference-subline exact normalized match with monotone sequence')
        if len(m2)>len(best):best=m2
    if len(s_bi)>=6 and len(t_bi)>=6:
        m3=_run_exact_match_pass(s_bi,t_bi,lambda e:_extract_latin_subline(visible(e)),lambda e:_extract_latin_subline(visible(e)),'Bilingual dual-subline exact normalized match with monotone sequence')
        if len(m3)>len(best):best=m3
    return best

def sample(anchors,duration):
    if len(anchors)<=30:return anchors
    goal=max(12,min(60,int(float(duration)/120+.999)+4))
    if len(anchors)<=goal:return anchors
    chosen=[];used=set()
    for i in range(goal):
        target=anchors[0].source+(anchors[-1].source-anchors[0].source)*Fraction(i,goal-1)
        q=min((q for q in anchors if q.id not in used),key=lambda q:abs(q.source-target));chosen.append(q);used.add(q.id)
    chosen.sort(key=lambda q:q.source)
    for i,q in enumerate(chosen):q.id=str(i+1)
    return chosen

def coverage(anchors,duration,last_reference=None):
    if not anchors:return dict(sufficient=False,reason='No content-verified anchors')
    span=anchors[-1].source-anchors[0].source;minimum=max(6,min(40,int(float(duration)/120+.999)))
    quarter=[sum(float(duration)*i/4<=float(q.source)<float(duration)*(i+1)/4 for q in anchors) for i in range(4)]
    last=last_reference if last_reference is not None else rational(duration)
    good=len(anchors)>=minimum and anchors[0].source<=min(300,rational(duration)/4) and last-anchors[-1].target<=min(180,rational(duration)/4) and min(quarter)>= (3 if minimum>=20 else 1)
    return dict(sufficient=good,verified=len(anchors),minimum=minimum,quarter_counts=quarter,span_seconds=float(span),first_seconds=float(anchors[0].source),last_seconds=float(anchors[-1].target),reason='' if good else 'Insufficient independent content evidence or coverage; inspect long dialogue gaps/tail')
