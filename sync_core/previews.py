import math,csv,re
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .reporting import csv_write
from .timeline import decimal
from .textio import sha_file

_PLACEHOLDER_RE=re.compile(r'^[\s\-–—_.,!?;:♪♫…"\'()\[\]]+$')

def _is_dialogue_sup_event(doc, ev):
    """Filter out non-bottom FX/lyrics/title cards when generating PGS visual sync candidates."""
    try:
        frame=doc.raw_events[int(ev.id)-1]['frame']
        ch=int(frame.get('height') or 1080)
        cw=int(frame.get('width') or 1920)
        objs=frame.get('objects') or []
        if not objs:return False
        scale=ch/1080.0
        # Check whether at least one object sits in the lower 40% centered band (covers 16:9 and 2.39:1)
        for o in objs:
            y=int(o.get('y',0));h=int(o.get('height',0));x=int(o.get('x',0));w=int(o.get('width',0))
            cx_err=abs((x+w*0.5)-cw*0.5)/max(1.0,float(cw))
            if y>=int(round(650*scale)) and (y+h)<=ch and h<=int(round(250*scale)) and cx_err<=0.18:
                return True
        return False
    except Exception:
        return True

def _load_cjk_font(size=18):
    for p in (
        r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\simhei.ttf',
        '/System/Library/Fonts/PingFang.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ):
        if Path(p).is_file():
            try:return ImageFont.truetype(p,size)
            except Exception:pass
    return ImageFont.load_default(size=size)

def candidate_pairs(source,reference,out,count=None,duration=None):
    se_all=[e for e in source.events if e.end is None or e.end-e.start>=.8]
    if source.format=='sup':
        se_dlg=[e for e in se_all if _is_dialogue_sup_event(source,e)]
        se=se_dlg if len(se_dlg)>=15 else se_all
    else:
        se=se_all
    re_clean=[e for e in reference.events if not _PLACEHOLDER_RE.fullmatch(str(e.meta.get('visible_text',e.text) or '').strip())]
    re_ev=re_clean if len(re_clean)>=10 else reference.events
    if not se or not re_ev:return []
    if count is None:
        dur_f=float(duration) if duration is not None else float(max(e.end or e.start for e in re_ev))
        minimum=max(6,min(40,int(dur_f/120+.999)))
        count=max(30,int(math.ceil(minimum*1.45)))
    x=np.array([float(e.start) for e in se]);y=np.array([float(e.start) for e in re_ev]);best=(float('inf'),1.,0.)
    def near(values):
        i=np.searchsorted(y,values).clip(1,max(1,len(y)-1))
        if len(y)==1:return np.zeros(len(values),dtype=int)
        return np.where(abs(y[i-1]-values)<=abs(y[i]-values),i-1,i)
    # Candidate generation only; never emitted as verified matches or calibration parameters.
    for a in np.linspace(.8,1.3,101):
        for b in np.linspace(-30,30,121):
            v=x*a+b;dist=np.sort(abs(v-y[near(v)]));score=float(np.mean(dist[:max(1,int(len(dist)*.6))]**2))
            if score<best[0]:best=(score,float(a),float(b))
    for a in np.linspace(best[1]-.006,best[1]+.006,121):
        for b in np.linspace(best[2]-.6,best[2]+.6,61):
            v=x*a+b;dist=np.sort(abs(v-y[near(v)]));score=float(np.mean(dist[:max(1,int(len(dist)*.6))]**2))
            if score<best[0]:best=(score,float(a),float(b))
    rows=[];used=set();source_sha=sha_file(source.path);reference_sha=sha_file(reference.path)
    for target in np.linspace(x[0],x[-1],min(count,len(se))):
        e=min((e for e in se if e.id not in used),key=lambda e:abs(float(e.start)-target));used.add(e.id);r=re_ev[int(near(np.array([float(e.start)*best[1]+best[2]]))[0])]
        rows.append(dict(id=str(len(rows)+1),source_event_id=e.id,reference_event_id=r.id,source_seconds=str(e.start),target_seconds=str(r.start),verified='false',confidence='unverified',evidence='',type='dialogue_or_verified_visual_event',source_sha256=source_sha,reference_sha256=reference_sha))
    csv_write(Path(out)/'candidate_anchors.csv',rows,list(rows[0]));font=_load_cjk_font(18)
    def picture(doc,e):
        if doc.format=='sup':
            from .formats.pgs_decode import render
            return render(doc.raw_events[int(e.id)-1]['frame'])
        im=Image.new('RGBA',(740,200),(0,0,0,0));d=ImageDraw.Draw(im);text=e.meta.get('visible_text',e.text)
        # Visible text is also saved in candidate JSON if the fallback font lacks glyph coverage.
        import textwrap
        d.multiline_text((5,5),'\n'.join(textwrap.wrap(text,65)),font=font,fill='white');return im
    def render_page(part,path,contexts=False):
        sheet=Image.new('RGB',(1600,len(part)*280),(23,27,35));d=ImageDraw.Draw(sheet)
        for i,(label,s,r) in enumerate(part):
            top=i*280;d.text((12,top+8),label,font=font,fill='white')
            for xpos,doc,e in [(15,source,s),(815,reference,r)]:
                im=picture(doc,e);im.thumbnail((760,220));sheet.paste(im,(xpos+(760-im.width)//2,top+45+(220-im.height)//2),im)
        sheet.save(path)
    items=[];source_by={e.id:i for i,e in enumerate(source.events)};ref_by={e.id:i for i,e in enumerate(reference.events)}
    for q in rows:
        si=source_by[q['source_event_id']];ri=ref_by[q['reference_event_id']];s=source.events[si];r=reference.events[ri]
        label=f"Candidate {q['id']} | source {s.id} {float(s.start):.3f}s | reference {r.id} {float(r.start):.3f}s"
        items.append((label,s,r));part=[]
        for shift in [-1,0,1]:
            ss=source.events[max(0,min(len(source.events)-1,si+shift))];rr=reference.events[max(0,min(len(reference.events)-1,ri+shift))]
            part.append((label+f' context {shift:+} | E{ss.id}/{rr.id}',ss,rr))
        render_page(part,Path(out)/f"context_{int(q['id']):03}.png")
    for page in range(math.ceil(len(items)/5)):render_page(items[page*5:page*5+5],Path(out)/f'candidates_{page+1:02}.png')
    return rows
