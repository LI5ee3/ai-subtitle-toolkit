from fractions import Fraction
import math
import numpy as np
from .timeline import Timeline,SyncError,rational

def ols(anchors,ids,fixed=None):
    n=len(ids);sx=sum((anchors[i].source for i in ids),Fraction());sy=sum((anchors[i].target for i in ids),Fraction())
    if fixed is None:
        den=n*sum((anchors[i].source**2 for i in ids),Fraction())-sx*sx
        if not den:raise SyncError('No time span to estimate slope','REVIEW')
        a=(n*sum((anchors[i].source*anchors[i].target for i in ids),Fraction())-sx*sy)/den
    else:a=rational(fixed)
    return Timeline(a,(sy-a*sx)/n)

def metrics(timeline,anchors,ids):
    r=np.array([float((timeline.exact(anchors[i].source)-anchors[i].target)*1000) for i in ids])
    return dict(n=len(ids),mae_ms=float(np.mean(abs(r))),rmse_ms=float(np.sqrt(np.mean(r*r))),max_abs_ms=float(max(abs(r))),median_ms=float(np.median(r)),p05_ms=float(np.percentile(r,5)),p95_ms=float(np.percentile(r,95)))

def segmentation(anchors,ids,quantum=Fraction(1001,24000)):
    if len(ids)<8:return dict(tested=False,strong=False,reason='Need >=8 independent anchors for split scan')
    x=np.array([float(anchors[i].source) for i in ids]);y=np.array([float(anchors[i].target) for i in ids]);n=len(x);xx=x-x.mean();A=np.column_stack([xx,np.ones(n)])
    q_ms=max(25.0,float(quantum)*1000.0)
    def solve(mat,k):
        coef=np.linalg.lstsq(mat,y,rcond=None)[0]
        r=mat@coef-y
        return n*math.log(max(float(r@r)/n,1e-20))+k*math.log(n),coef,r
    base,_,base_r=solve(A,2)
    base_rmse_ms=float(np.sqrt(np.mean(base_r*base_r))*1000.0)
    base_max_ms=float(np.max(np.abs(base_r))*1000.0)
    step=[];piece=[]
    min_side=3 if n<20 else 5
    for split in range(min_side,n-min_side+1):
        flag=(np.arange(n)>=split).astype(float)
        b_s,c_s,_=solve(np.column_stack([A,flag]),4)
        b_p,c_p,_=solve(np.column_stack([A,flag,flag*xx]),5)
        step.append((base-b_s,split,abs(float(c_s[2]))*1000.0))
        piece.append((base-b_p,split,abs(float(c_p[2]))*1000.0))
    sd,si,s_jump_ms=max(step,key=lambda t:t[0]);pd,pi,p_jump_ms=max(piece,key=lambda t:t[0])
    # Suppress scale-invariant BIC false alarms when all residuals are already sub-frame quantization jitter
    subframe_jitter=(base_rmse_ms<=q_ms and base_max_ms<=max(50.0,1.5*q_ms))
    real_jump=(max(s_jump_ms,p_jump_ms)>=max(70.0,1.8*q_ms))
    is_strong=bool(max(sd,pd)>=10 and (not subframe_jitter) and real_jump)
    return dict(tested=True,strong=is_strong,step_delta_bic=sd,two_line_delta_bic=pd,step_jump_ms=round(s_jump_ms,2),base_rmse_ms=round(base_rmse_ms,2),step_between_seconds=[float(x[si-1]),float(x[si])],two_line_between_seconds=[float(x[pi-1]),float(x[pi])])

def propose_piecewise_segments(anchors,max_segments=5,min_pts=None,bic_threshold=10.0):
    """Recursively partition anchors using BIC step/piecewise breakpoints to propose candidate
    segments for theatrical-vs-extended or multi-cut releases (requires explicit verification before apply).
    """
    n=len(anchors)
    if min_pts is None:min_pts=3 if n<20 else 4
    if n<min_pts*2:return []
    def _split_range(i0,i1,depth):
        sub_ids=list(range(i0,i1))
        if depth<=0 or len(sub_ids)<min_pts*2:return [(i0,i1)]
        x=np.array([float(anchors[i].source) for i in sub_ids])
        y=np.array([float(anchors[i].target) for i in sub_ids])
        m=len(x);xx=x-x.mean();A=np.column_stack([xx,np.ones(m)])
        def bic(mat,k):
            r=mat@np.linalg.lstsq(mat,y,rcond=None)[0]-y
            return m*math.log(max(float(r@r)/m,1e-20))+k*math.log(m)
        base=bic(A,2);best_gain=0.0;best_sp=None
        for sp in range(min_pts,m-min_pts+1):
            flag=(np.arange(m)>=sp).astype(float)
            g1=base-bic(np.column_stack([A,flag]),4)
            g2=base-bic(np.column_stack([A,flag,flag*xx]),5)
            g=max(g1,g2)
            if g>best_gain:best_gain=g;best_sp=sp
        if best_sp is None or best_gain<bic_threshold:return [(i0,i1)]
        mid=i0+best_sp
        return _split_range(i0,mid,depth-1)+_split_range(mid,i1,depth-1)
    spans=_split_range(0,n,max_segments-1)
    out=[]
    for idx,(a0,a1) in enumerate(spans):
        ids=list(range(a0,a1))
        t_shift=ols(anchors,ids,Fraction(1))
        t_free=ols(anchors,ids,None)
        m_shift=metrics(t_shift,anchors,ids);m_free=metrics(t_free,anchors,ids)
        use_free=(m_shift['rmse_ms']-m_free['rmse_ms'])>=15.0 and abs(float(t_free.scale)-1.0)>0.0005
        chosen=t_free if use_free else t_shift
        cm=m_free if use_free else m_shift
        seg_start=Fraction(0) if idx==0 else (anchors[a0-1].source+anchors[a0].source)/2
        seg_end=None if idx==len(spans)-1 else (anchors[a1-1].source+anchors[a1].source)/2
        out.append(dict(
            segment_id=idx+1,
            start_sec=round(float(seg_start),3),
            end_sec=None if seg_end is None else round(float(seg_end),3),
            anchor_count=len(ids),
            scale=str(chosen.scale),
            scale_decimal=round(float(chosen.scale),9),
            offset_sec=round(float(chosen.offset),6),
            offset_ms=round(float(chosen.offset*1000),2),
            rmse_ms=round(cm['rmse_ms'],2),
            max_abs_ms=round(cm['max_abs_ms'],2),
            verified=False,
            note='PROPOSED by BIC split scan — verify cut boundary content/audio before setting verified=true',
        ))
    return out

def fit(anchors,standards=(),*,source_end=None,quantum=Fraction(1001,24000),bootstrap=5000):
    if len(anchors)<3:raise SyncError('Need >=3 content-verified anchors','REVIEW')
    if any(not a.verified or not a.evidence for a in anchors):raise SyncError('Unverified anchors cannot enter fit')
    if len({a.source for a in anchors})!=len(anchors) or any(a.source>=b.source or a.target>=b.target for a,b in zip(anchors,anchors[1:])):raise SyncError('Duplicate/reversed anchor times; review content alignment','REVIEW')
    x=np.array([float(a.source) for a in anchors]);y=np.array([float(a.target) for a in anchors]);ids=np.arange(len(anchors))
    slopes=[(y[j]-y[i])/(x[j]-x[i]) for i in ids for j in ids if j>i];ta=float(np.median(slopes));tb=float(np.median(y-ta*x));r=y-ta*x-tb;center=float(np.median(r));mad=float(np.median(abs(r-center)))
    threshold=max(3*1.4826*mad,2*float(quantum));mask=abs(r-center)<=threshold;inside=ids[mask]
    if len(inside)<3:raise SyncError('Fewer than three robust inliers','REVIEW')
    standard_values=list(dict.fromkeys(rational(s) for s in standards if rational(s)>0 and rational(s)!=1))
    models=[];by={}
    for group,ii in [('all',ids),('inliers',inside)]:
        for label,s in [('A',Fraction(1))]+[(f'B:{v}',v) for v in standard_values]+[('C',None)]:
            t=ols(anchors,ii,s);m=dict(group=group,model=label,**t.json(),**metrics(t,anchors,ii),all_verified=metrics(t,anchors,ids));models.append(m);by[group,label]=(t,m)
    best,bm=by['inliers','C'];end=rational(source_end if source_end is not None else anchors[-1].source)
    rng=np.random.default_rng(20261017);boot=[]
    if bootstrap:
        for _ in range(bootstrap):
            ii=rng.choice(inside,len(inside),replace=True);xx=x[ii];yy=y[ii];xc=xx-xx.mean();den=xc@xc
            if den:boot.append(float((xc@(yy-yy.mean()))/den))
    ci=np.percentile(boot,[2.5,97.5]).tolist() if boot else None
    comparisons=[];eligible=[]
    for label in ['A']+[f'B:{v}' for v in standard_values]:
        t,m=by['inliers',label];gap=float(max(abs(t.exact(v)-best.exact(v)) for v in [Fraction(0),end])*1000);gain=m['rmse_ms']-bm['rmse_ms']
        within=ci is None or ci[0]<=float(t.scale)<=ci[1]
        small=gain<5 and gap<80
        comparisons.append(dict(model=label,rmse_improvement_free_ms=gain,max_prediction_difference_ms=gap,within_bootstrap=within,small_improvement=small))
        if small and within:eligible.append((label,t,m))
    # Prefer independently supported shift/standard models only when free fit adds little.
    if eligible:label,chosen,cm=min(eligible,key=lambda v:(v[0]!='A',v[2]['rmse_ms']))
    else:label,chosen,cm='C',best,bm
    allseg=segmentation(anchors,ids,quantum=quantum);inseg=segmentation(anchors,inside,quantum=quantum)
    review=allseg['strong'] or inseg['strong'];poor=cm['rmse_ms']>250 or len(inside)<len(anchors)*.65
    if poor:review=True
    return dict(selected=chosen.json(),selected_model=label,selected_metrics=cm,models=models,comparisons=comparisons,inlier_ids=[anchors[i].id for i in inside],outlier_ids=[anchors[i].id for i in ids[~mask]],
        robust=dict(method='Theil-Sen + symmetric 3*1.4826*MAD, two-time-quantum floor',a=ta,b_seconds=tb,mad_ms=mad*1000,threshold_ms=threshold*1000),
        bootstrap_slope_95=ci,segment_all=allseg,segment_inliers=inseg,needs_review=bool(review),poor_linear_fit=bool(poor),all_best=by['all','C'][0].json(),inlier_best=best.json())
