import csv,json,math
from pathlib import Path
from fractions import Fraction
from .timeline import decimal

def json_write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def csv_write(path,rows,fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def events_write(doc,path):
    csv_write(path,[dict(event_id=e.id,start_seconds=str(e.start),end_seconds='' if e.end is None else str(e.end),start_ms=decimal(e.start*1000,6),end_ms='' if e.end is None else decimal(e.end*1000,6),kind=e.kind,text=e.text) for e in doc.events],['event_id','start_seconds','end_seconds','start_ms','end_ms','kind','text'])
def anchor_rows(anchors,inliers=()):
    return [dict(id=q.id,type=q.kind,source_event_id=q.source_id,reference_event_id=q.reference_id,source_seconds=str(q.source),target_seconds=str(q.target),source_ms=decimal(q.source*1000,6),target_ms=decimal(q.target*1000,6),delta_ms=decimal((q.source-q.target)*1000,6),verified=str(q.verified).lower(),confidence=q.confidence,evidence=q.evidence,inlier=q.id in inliers) for q in anchors]
def anchors_write(path,anchors,inliers=()):
    csv_write(path,anchor_rows(anchors,inliers),['id','type','source_event_id','reference_event_id','source_seconds','target_seconds','source_ms','target_ms','delta_ms','verified','confidence','evidence','inlier'])
def table(rows):
    if not rows:return 'No applicable rows.'
    keys=list(rows[0]);esc=lambda v:str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(keys)+' |','|'+'|'.join('---' for _ in keys)+'|']+['| '+' | '.join(esc(r.get(k,'')) for k in keys)+' |' for r in rows])
def reports(out,result,anchors=(),residuals=()):
    out=Path(out);fit=result.get('fit') or {};selected=result.get('timeline')
    analysis=f'''# Subtitle synchronization analysis

Status: **{result['status']}**. {result.get('reason','')}

Source: `{result.get('source','')}`. Target video: `{result.get('video','not supplied')}`. Reference: `{result.get('reference','not supplied')}`.

Mode: {result.get('mode')}; input format: {result.get('format')}. User-specified manual parameters are not presented as independently fitted parameters.

## Evidence and coverage

{json.dumps(result.get('coverage',{}),ensure_ascii=False,indent=2)}

{table(anchor_rows(anchors,fit.get('inlier_ids',[])))}

## Model comparison

{table([{k:m[k] for k in ['group','model','n','scale_decimal','offset_ms','mae_ms','rmse_ms','max_abs_ms']} for m in fit.get('models',[])])}

Selected timeline: `{selected}`. Selection comparisons: `{fit.get('comparisons',[])}`.

Robust classification: `{fit.get('robust',{})}`. Outliers remain in all-sample statistics and subtitle output. Bootstrap (conditional on fixed inliers): `{fit.get('bootstrap_slope_95')}`.

## Persistent-step checks

All: `{fit.get('segment_all',{})}`. Inliers: `{fit.get('segment_inliers',{})}`. Unresolved strong split evidence requires REVIEW; no automatic piecewise or per-cue retiming.

Video nominal/average frame rate and subtitle timestamp grid are separate evidence; neither alone proves dialogue speed drift. No OCR or image recreation is used. Normalization is only for matching, never written into subtitle text.

Long cue/anchor gaps and tail coverage must be reviewed; lack of anchors is not proof of synchronization. PGS unset zero DTS and original decode ordering are preserved; ambiguous wrap epochs are analyzed but not blindly retimed.
'''
    (out/'subtitle_analysis.md').write_text(analysis,encoding='utf-8')
    calibration=f'''# Subtitle calibration and verification

Status: **{result['status']}**. {result.get('reason','')}

Output: `{result.get('candidate','NOT GENERATED')}`. Formula: `{selected}`.

Parameter origin: {result.get('parameter_origin','analysis only')}. Delivered format remains {result.get('format')}; original input video and subtitle are read only. No final MKV or media mux feature exists.

## Integrity and format validation

```json
{json.dumps(result.get('validation',{}),ensure_ascii=False,indent=2,default=str)}
```

## Original-file protection

```json
{json.dumps(result.get('integrity',[]),ensure_ascii=False,indent=2)}
```

## Residuals from actual generated subtitle

{table(residuals)}

Statistics: `{result.get('statistics',{})}`. Actual output events are reparsed; theoretical predictions are used only to verify formula/quantization, not as a substitute for file measurements.

Positive residual = calibrated source starts later than reference. These are subtitle display-onset differences, not measurements of acoustic speech synchronization or an error guarantee for unsampled material.

## Playback review

{table([r for r in residuals if not r.get('inlier',True) or abs(float(r.get('calibrated_residual_ms',0)))>=250])}

Outliers are statistical, not proof of corrupt structure. Manual display timing or sentence splitting may explain local differences; cause is unverified without audio/scene review. Actual player acceptance is **PENDING** even when technical status is PASS. Optional checks labeled SKIPPED/REVIEW have not passed.
'''
    (out/'calibration_report.md').write_text(calibration,encoding='utf-8');json_write(out/'validation.json',result)

def charts(out,anchors,fit,residuals=()):
    if not anchors or not fit:return
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.load_default(size=15)
    def plot(name,points,lines,title):
        im=Image.new('RGB',(1200,700),'white');d=ImageDraw.Draw(im);left,right,top,bottom=105,1140,80,605
        xx=[p[0] for p in points]+[v[0] for line in lines for v in line[1]];yy=[p[1] for p in points]+[v[1] for line in lines for v in line[1]]
        xmax=max(xx)*1.02 or 1;ylo,yhi=min(yy),max(yy);pad=max((yhi-ylo)*.1,20);ylo-=pad;yhi+=pad
        px=lambda x:left+x/xmax*(right-left);py=lambda y:bottom-(y-ylo)/(yhi-ylo)*(bottom-top)
        d.text((left,20),title,font=font,fill='black');d.line((left,top,left,bottom,right,bottom),fill='black',width=2)
        for i in range(6):
            y=ylo+(yhi-ylo)*i/5;v=py(y);d.line((left,v,right,v),fill='#e5e7eb');d.text((8,v-8),f'{y:.0f} ms',font=font,fill='black')
            x=xmax*i/5;d.text((px(x)-15,bottom+12),f'{x:.1f}',font=font,fill='black')
        for x,y,flag in points:
            color='#187ea6' if flag else '#c44939';d.ellipse((px(x)-4,py(y)-4,px(x)+4,py(y)+4),fill=color)
        for color,line,label in lines:
            d.line([(px(x),py(y)) for x,y in line],fill=color,width=2);d.text((left,640+lines.index((color,line,label))*20),label,font=font,fill=color)
        d.text((right-200,bottom+40),'Source time (minutes)',font=font,fill='black');im.save(Path(out)/name)
    inside=set(fit['inlier_ids']);points=[(float(a.source)/60,float((a.source-a.target)*1000),a.id in inside) for a in anchors];end=float(anchors[-1].source);lines=[]
    for m in fit['models']:
        if m['group']=='inliers' and (m['model'].startswith('B') or m['model']=='C'):
            aa=float(Fraction(m['scale']));bb=float(Fraction(m['offset_seconds']));line=[(t/60,((1-aa)*t-bb)*1000) for t in [0,end]];lines.append(('#9b6bb0' if m['model']=='C' else '#d58426',line,m['model']+': a='+m['scale_decimal']))
    plot('drift_chart.png',points,lines,'Content-verified anchors: source - reference onset drift')
    if residuals:rp=[(float(r['source_ms'])/60000,float(r['calibrated_residual_ms']),r['inlier']) for r in residuals];title='Residuals read from ACTUAL output subtitle'
    else:
        a=Fraction(fit['selected']['scale']);b=Fraction(fit['selected']['offset_seconds']);rp=[(float(q.source)/60,float((a*q.source+b-q.target)*1000),q.id in inside) for q in anchors];title='Selected model residuals BEFORE generation (prediction)'
    plot('residual_chart.png',rp,[],title)
