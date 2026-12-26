import argparse,datetime,json,math,os
from pathlib import Path
from fractions import Fraction
from .timeline import Timeline,SyncError,rational,decimal,speed_scale,STANDARD_RATES
from .textio import sha_file
from .formats import read
from .anchors import load_csv,exact_text_matches,sample,coverage
from .fitting import fit,metrics
from .media import inspect_video,discover_reference,verify_reference_mapping
from .validation import decode_pgs,compatibility_container,ass_render
from .reporting import json_write,csv_write,events_write,anchors_write,reports,charts

def run(args):
    source_path=Path(args.subtitle).resolve()
    if not source_path.is_file():raise SyncError('Subtitle not found: '+str(source_path))
    video_path=Path(args.video).resolve() if args.video else None
    reference_path=Path(args.reference).resolve() if args.reference else None
    out=Path(args.out_dir).resolve() if args.out_dir else source_path.parent/(source_path.stem+'_subtitle_sync_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    if out in [source_path,video_path,reference_path]:raise SyncError('Output directory collides with an input file')
    if any(p is not None and p.is_relative_to(out) for p in [source_path,video_path,reference_path]):raise SyncError('Source/video/external reference must be outside the output directory')
    reserved={out/name for name in ['matched_anchors.csv','subtitle_analysis.md','calibration_report.md','validation.json','source_events.csv','reference_events.csv','calibrated_events.csv','calibration_validation.csv','playback_review.csv','candidate_anchors.csv']}
    # candidate_anchors.csv is an intentional review/resume input; no writer overwrites it when --anchors is supplied.
    reserved.discard(out/'candidate_anchors.csv')
    extra_inputs=[Path(p).resolve() for p in [args.anchors,args.segment_review] if p]
    if any(p in reserved for p in [source_path,video_path,reference_path]+extra_inputs):raise SyncError('A report output aliases an input file; choose a separate output directory')
    out.mkdir(parents=True,exist_ok=True);result=dict(status='BLOCKED',mode=args.mode,source=str(source_path),video=str(video_path) if video_path else None,reference=str(reference_path) if reference_path else None,format=source_path.suffix.lower().lstrip('.'),output_dir=str(out),candidate=None,player_acceptance='PENDING')
    protected=[];anchors=[];residuals=[];candidate=None;created=False;source=None;model=None
    def protect(path,full=True):
        if path is None or any(r['path']==str(path) for r in protected):return
        if not path.is_file():raise SyncError('Input not found: '+str(path))
        s=path.stat();protected.append(dict(path=str(path),sha256_before=sha_file(path) if full else None,size=s.st_size,mtime_ns=s.st_mtime_ns,full_hash=full))
    def quarantine_candidate():
        if created and candidate and candidate.exists():
            quarantine=candidate.with_name(candidate.stem+'.VALIDATION_FAILED'+candidate.suffix);number=1
            while quarantine.exists():
                quarantine=candidate.with_name(candidate.stem+f'.VALIDATION_FAILED.{number}'+candidate.suffix);number+=1
            candidate.rename(quarantine);result['quarantined_unverified_file']=str(quarantine)
        result['candidate']=None
    try:
        protect(source_path);protect(video_path,not args.skip_video_hash);protect(reference_path)
        for path in extra_inputs:protect(path)
        source=read(source_path,args.encoding);events_write(source,out/'source_events.csv')
        video=inspect_video(video_path,out) if video_path else None
        result['video_info']=video
        if reference_path is None and video_path is not None and args.mode!='retime':reference_path,origin=discover_reference(video_path,out,source.format,args.track_id);result['reference_origin']=origin;protect(reference_path)
        if reference_path is not None:
            result['reference']=str(reference_path);reference=read(reference_path,args.reference_encoding);events_write(reference,out/'reference_events.csv');result['reference_mapping']=verify_reference_mapping(reference,out)
        else:reference=None
        if args.mode=='retime':
            if args.scale is None or args.offset_ms is None:raise SyncError('retime/manual requires both --scale and --offset-ms')
            timeline=Timeline(rational(args.scale),rational(args.offset_ms)/1000);result['parameter_origin']='Explicit user manual parameters; no independent synchronization claim'
            if args.anchors:
                if reference is None:raise SyncError('Anchor validation needs --reference')
                anchors=load_csv(args.anchors,source,reference)
        else:
            if reference is None:raise SyncError('No reliable reference; supply --reference or verified anchors with a reference file','REVIEW')
            if args.anchors:anchors=load_csv(args.anchors,source,reference)
            elif source.format!='sup' and reference.format!='sup':anchors=sample(exact_text_matches(source,reference),max(e.end or e.start for e in reference.events))
            if not anchors:
                from .previews import candidate_pairs
                dur_est=rational(video['format']['duration']) if video else max(e.end or e.start for e in reference.events)
                candidate_pairs(source,reference,out,duration=dur_est)
                raise SyncError('No content-verified matches. Review candidate/context images, record evidence/verified=true in candidate_anchors.csv, then rerun with --anchors. Time proximity is not evidence.','REVIEW')
            anchors.sort(key=lambda a:a.source)
            duration=rational(video['format']['duration']) if video else max(e.end or e.start for e in reference.events)
            lastref=max(e.start for e in reference.events)
            result['coverage']=coverage(anchors,duration,lastref)
            standards=[]
            if args.source_fps and args.target_fps:standards.append(speed_scale(args.source_fps,args.target_fps));result['standard_evidence']='User-specified source and target playback rates'
            elif args.source_fps and video:
                vs=next(s for s in video['streams'] if s['codec_type']=='video');standards.append(speed_scale(args.source_fps,vs['avg_frame_rate']));result['standard_evidence']='User source playback rate and measured target metadata rate'
            elif source.format=='sup' and video and source.sets:
                grid=math.gcd(*(s['pts'] for s in source.sets));rate=Fraction(90000,grid) if grid else Fraction(0);target=next(s for s in video['streams'] if s['codec_type']=='video')['avg_frame_rate']
                if rate in STANDARD_RATES and target!='0/0':standards.append(speed_scale(rate,target));result['standard_evidence']='Subtitle timestamp creation grid plus target frame rate; source encoded video FPS not measured'
            if args.standard_scale:standards.extend(rational(s) for s in args.standard_scale)
            end=max(e.end or e.start for e in source.events)
            targetfps=next((s.get('avg_frame_rate') for s in video['streams'] if s['codec_type']=='video'),None) if video else None
            quantum=1/rational(targetfps) if targetfps and targetfps!='0/0' else Fraction(1,25)
            model=fit(anchors,standards,source_end=end,quantum=quantum);result['fit']=model
            timeline=Timeline(model['selected']['scale'],model['selected']['offset_seconds']);result['parameter_origin']='Independent fit of content-verified anchors'
            if not result['coverage']['sufficient']:raise SyncError(result['coverage']['reason'],'REVIEW')
            if model['needs_review']:
                reviewed=False
                if args.segment_review:
                    review=json.loads(Path(args.segment_review).read_text(encoding='utf-8-sig'))
                    reviewed=bool(not model['poor_linear_fit'] and review.get('persistent_jump_found') is False and review.get('reviewer') and review.get('evidence') and review.get('source_sha256')==sha_file(source_path) and review.get('reference_sha256')==sha_file(reference_path))
                    result['segment_review']=review
                if not reviewed:raise SyncError('Persistent-step alert, heavy outlier burden or weak linear fit needs content/scene review. No piecewise retiming performed.','REVIEW')
        result['timeline']=timeline.json()
        anchors_write(out/'matched_anchors.csv',anchors,model['inlier_ids'] if model else [])
        if args.mode=='analyze':result.update(status='PASS',reason='Analysis complete; generation explicitly disabled');return result
        name=source_path.stem+'.Synced'+source_path.suffix;candidate=out/name
        if candidate.exists() or candidate.resolve() in [source_path,reference_path,video_path]:raise SyncError('Candidate exists or aliases an input; refusing overwrite')
        data,plan=source.plan(timeline)
        with candidate.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        created=True;actual=read(candidate,args.encoding);validation=source.verify(actual,timeline,plan)
        if candidate.read_bytes()!=data:raise SyncError('Actual output bytes differ from preflight plan')
        validation['source_sha256']=sha_file(source_path);validation['candidate_sha256']=sha_file(candidate)
        if actual.format=='sup':
            validation['full_pgs_decode']=decode_pgs(actual,out/'tool_validation')
            if args.compat_container:validation['optional_internal_matroska']=compatibility_container(actual,out/'internal_compatibility')
        elif actual.format in ['ass','ssa'] and not args.skip_render:validation['libass_representative_frames']=ass_render(source,actual,timeline,out/'render_validation')
        else:validation['optional_renderer']=dict(status='SKIPPED',reason='Not applicable or explicitly disabled')
        if anchors:
            inside=set(model['inlier_ids']) if model else {q.id for q in anchors};byid={e.id:e for e in actual.events}
            actual_anchors=[]
            from .anchors import Anchor
            for q in anchors:
                if q.source_id not in byid:raise SyncError('Actual output anchor event missing')
                measured=byid[q.source_id].start
                residuals.append(dict(id=q.id,type=q.kind,source_ms=decimal(q.source*1000,6),calibrated_ms=decimal(measured*1000,6),reference_ms=decimal(q.target*1000,6),original_delta_ms=decimal((q.source-q.target)*1000,6),calibrated_residual_ms=decimal((measured-q.target)*1000,6),inlier=q.id in inside,evidence=q.evidence))
                actual_anchors.append(Anchor(q.id,measured,q.target,evidence=q.evidence))
            result['statistics']={}
            for label,ii in [('all',list(range(len(anchors)))),('inliers',[i for i,q in enumerate(anchors) if q.id in inside])]:
                result['statistics'][label]=dict(before=metrics(Timeline(1),anchors,ii),after_actual_file=metrics(Timeline(1),actual_anchors,ii))
        csv_write(out/'calibration_validation.csv',residuals,['id','type','source_ms','calibrated_ms','reference_ms','original_delta_ms','calibrated_residual_ms','inlier','evidence'])
        csv_write(out/'playback_review.csv',[r for r in residuals if not r['inlier'] or abs(float(r['calibrated_residual_ms']))>=250],['id','type','source_ms','calibrated_ms','reference_ms','calibrated_residual_ms','inlier','evidence'])
        events_write(actual,out/'calibrated_events.csv');result['validation']=validation
        optional=[v.get('status') for v in validation.values() if isinstance(v,dict)]
        result.update(status='REVIEW' if 'REVIEW' in optional or actual.format=='sup' and validation['full_pgs_decode']['status']!='PASS' else 'PASS',reason='Format/data/timeline validation complete; actual player acceptance PENDING',candidate=str(candidate))
        return result
    except SyncError as exc:
        result.update(status=exc.status,reason=str(exc))
        quarantine_candidate()
        return result
    except Exception as exc:
        result.update(status='BLOCKED',reason=f'{type(exc).__name__}: {exc}')
        quarantine_candidate()
        return result
    finally:
        for record in protected:
            path=Path(record['path'])
            try:
                s=path.stat();after=sha_file(path) if record['full_hash'] else None
                record.update(sha256_after=after,unchanged=record['size']==s.st_size and record['mtime_ns']==s.st_mtime_ns and record['sha256_before']==after)
            except OSError as exc:record.update(sha256_after=None,unchanged=False,error=str(exc))
            if not record['unchanged']:
                result.update(status='BLOCKED',reason='Original input changed or became unreadable during execution: '+str(path));quarantine_candidate()
        result['integrity']=protected
        if model and 'timeline' not in result:result['timeline']=model['selected']
        if 'fit' not in result and model:result['fit']=model
        anchors_write(out/'matched_anchors.csv',anchors,model['inlier_ids'] if model else [])
        reports(out,result,anchors,residuals)
        if model:charts(out,anchors,model,residuals)

def batch(manifest,out):
    path=Path(manifest).resolve();data=json.loads(path.read_text(encoding='utf-8-sig'));jobs=data.get('jobs')
    if path==Path(out).resolve()/'batch_summary.json':raise SyncError('Batch summary aliases the input manifest')
    if not isinstance(jobs,list) or not jobs:raise SyncError('Batch manifest needs a nonempty jobs array')
    from .cli import parser
    configs=[];destinations=set()
    for i,job in enumerate(jobs):
        if not isinstance(job,dict) or 'subtitle' not in job:raise SyncError('Every batch job must explicitly map a subtitle and target/reference')
        mode=job.get('mode','auto')
        if mode not in ['auto','analyze','retime']:raise SyncError('Unsupported batch job mode')
        tokens=[mode]
        for k,v in job.items():
            if k in ['mode','id']:continue
            flag='--'+k.replace('_','-')
            if isinstance(v,bool):
                if v:tokens.append(flag)
            elif isinstance(v,list):
                for item in v:tokens.extend([flag,str(item)])
            else:
                if k in ['subtitle','video','reference','anchors','segment_review','out_dir']:v=str((path.parent/str(v)).resolve())
                tokens.extend([flag,str(v)])
        if 'out_dir' not in job:tokens.extend(['--out-dir',str(Path(out).resolve()/f'job_{i+1:03}')])
        args=parser().parse_args(tokens);dest=Path(args.out_dir).resolve()
        if dest in destinations:raise SyncError('Batch output directories must be distinct')
        destinations.add(dest);configs.append(args)
    for args in configs:
        for value in [args.subtitle,args.video,args.reference]:
            if value and any(Path(value).resolve().is_relative_to(dest) for dest in destinations):raise SyncError('A batch input is inside a job output directory')
    results=[run(a) for a in configs];summary=dict(status='PASS' if all(r['status']=='PASS' for r in results) else 'REVIEW',jobs=results,shared_parameters=False)
    Path(out).mkdir(parents=True,exist_ok=True);json_write(Path(out)/'batch_summary.json',summary);return summary
