import datetime,json,math,os
from pathlib import Path
from fractions import Fraction
from .timeline import Timeline,SyncError,rational,speed_scale,STANDARD_RATES
from .textio import sha_file,json_write,anchors_write
from .formats import read
from .anchors import Anchor,load_csv,exact_text_matches,sample,coverage
from .fitting import fit,metrics
from .media import inspect_video,discover_reference,verify_reference_mapping
from .validation import decode_pgs,compatibility_container,ass_render

def run(
    *,
    mode,
    subtitle,
    out_dir=None,
    video=None,
    reference=None,
    anchors=None,
    track_id=None,
    encoding=None,
    reference_encoding=None,
    source_fps=None,
    target_fps=None,
    scale=None,
    offset_ms=None,
    segment_review=None,
    compat_container=False,
    skip_video_hash=True,
    skip_render=False,
):
    source_path=Path(subtitle).resolve()
    if not source_path.is_file():raise SyncError('Subtitle not found: '+str(source_path))
    video_path=Path(video).resolve() if video else None
    reference_path=Path(reference).resolve() if reference else None
    out=Path(out_dir).resolve() if out_dir else source_path.parent/(source_path.stem+'_subtitle_sync_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    if out in [source_path,video_path,reference_path]:raise SyncError('Output directory collides with an input file')
    if any(p is not None and p.is_relative_to(out) for p in [source_path,video_path,reference_path]):raise SyncError('Source/video/external reference must be outside the output directory')
    reserved={out/name for name in ['matched_anchors.csv','validation.json']}
    extra_inputs=[Path(p).resolve() for p in [anchors,segment_review] if p]
    if any(p in reserved for p in [source_path,video_path,reference_path]+extra_inputs):raise SyncError('A report output aliases an input file; choose a separate output directory')
    out.mkdir(parents=True,exist_ok=True);result=dict(status='BLOCKED',mode=mode,source=str(source_path),video=str(video_path) if video_path else None,reference=str(reference_path) if reference_path else None,format=source_path.suffix.lower().lstrip('.'),output_dir=str(out),candidate=None,player_acceptance='PENDING')
    protected=[];loaded_anchors=[];candidate=None;created=False;source=None;model=None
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
        protect(source_path);protect(video_path,not skip_video_hash);protect(reference_path)
        for path in extra_inputs:protect(path)
        source=read(source_path,encoding)
        video_info=inspect_video(video_path,out) if video_path else None
        result['video_info']=video_info
        if reference_path is None and video_path is not None and mode!='retime':reference_path,origin=discover_reference(video_path,out,source.format,track_id);result['reference_origin']=origin;protect(reference_path)
        if reference_path is not None:
            result['reference']=str(reference_path);ref_doc=read(reference_path,reference_encoding);result['reference_mapping']=verify_reference_mapping(ref_doc,out)
        else:ref_doc=None
        if mode=='retime':
            if scale is None or offset_ms is None:raise SyncError('retime/manual requires both --scale and --offset-ms')
            timeline=Timeline(rational(scale),rational(offset_ms)/1000);result['parameter_origin']='Explicit user manual parameters; no independent synchronization claim'
            if anchors:
                if ref_doc is None:raise SyncError('Anchor validation needs --reference')
                loaded_anchors=load_csv(anchors,source,ref_doc)
        else:
            if ref_doc is None:raise SyncError('No reliable reference; supply --reference or verified anchors with a reference file','REVIEW')
            if anchors:loaded_anchors=load_csv(anchors,source,ref_doc)
            elif source.format!='sup' and ref_doc.format!='sup':loaded_anchors=sample(exact_text_matches(source,ref_doc),max(e.end or e.start for e in ref_doc.events))
            if not loaded_anchors:
                from .previews import candidate_pairs
                dur_est=rational(video_info['format']['duration']) if video_info else max(e.end or e.start for e in ref_doc.events)
                candidate_pairs(source,ref_doc,out,duration=dur_est)
                raise SyncError('No content-verified matches. Review candidate/context images, record evidence/verified=true in candidate_anchors.csv, then rerun with --anchors. Time proximity is not evidence.','REVIEW')
            loaded_anchors.sort(key=lambda a:a.source)
            duration=rational(video_info['format']['duration']) if video_info else max(e.end or e.start for e in ref_doc.events)
            lastref=max(e.start for e in ref_doc.events)
            result['coverage']=coverage(loaded_anchors,duration,lastref)
            standards=[]
            if source_fps and target_fps:standards.append(speed_scale(source_fps,target_fps));result['standard_evidence']='User-specified source and target playback rates'
            elif source_fps and video_info:
                vs=next(s for s in video_info['streams'] if s['codec_type']=='video');standards.append(speed_scale(source_fps,vs['avg_frame_rate']));result['standard_evidence']='User source playback rate and measured target metadata rate'
            elif source.format=='sup' and video_info and source.sets:
                grid=math.gcd(*(s['pts'] for s in source.sets));rate=Fraction(90000,grid) if grid else Fraction(0);target=next(s for s in video_info['streams'] if s['codec_type']=='video')['avg_frame_rate']
                if rate in STANDARD_RATES and target!='0/0':standards.append(speed_scale(rate,target));result['standard_evidence']='Subtitle timestamp creation grid plus target frame rate; source encoded video FPS not measured'
            end=max(e.end or e.start for e in source.events)
            targetfps=next((s.get('avg_frame_rate') for s in video_info['streams'] if s['codec_type']=='video'),None) if video_info else None
            quantum=1/rational(targetfps) if targetfps and targetfps!='0/0' else Fraction(1,25)
            model=fit(loaded_anchors,standards,source_end=end,quantum=quantum);result['fit']=model
            timeline=Timeline(model['selected']['scale'],model['selected']['offset_seconds']);result['parameter_origin']='Independent fit of content-verified anchors'
            if not result['coverage']['sufficient']:raise SyncError(result['coverage']['reason'],'REVIEW')
            if model['needs_review']:
                reviewed=False
                if segment_review:
                    review=json.loads(Path(segment_review).read_text(encoding='utf-8-sig'))
                    reviewed=bool(not model['poor_linear_fit'] and review.get('persistent_jump_found') is False and review.get('reviewer') and review.get('evidence') and review.get('source_sha256')==sha_file(source_path) and review.get('reference_sha256')==sha_file(reference_path))
                    result['segment_review']=review
                if not reviewed:raise SyncError('Persistent-step alert, heavy outlier burden or weak linear fit needs content/scene review. No piecewise retiming performed.','REVIEW')
        result['timeline']=timeline.json()
        anchors_write(out/'matched_anchors.csv',loaded_anchors,model['inlier_ids'] if model else [])
        if mode=='analyze':result.update(status='PASS',reason='Analysis complete; generation explicitly disabled');return result
        name=source_path.stem+'.Synced'+source_path.suffix;candidate=out/name
        if candidate.exists() or candidate.resolve() in [source_path,reference_path,video_path]:raise SyncError('Candidate exists or aliases an input; refusing overwrite')
        data,plan=source.plan(timeline)
        with candidate.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        created=True;actual=read(candidate,encoding);validation=source.verify(actual,timeline,plan)
        if candidate.read_bytes()!=data:raise SyncError('Actual output bytes differ from preflight plan')
        validation['source_sha256']=sha_file(source_path);validation['candidate_sha256']=sha_file(candidate)
        if actual.format=='sup':
            validation['full_pgs_decode']=decode_pgs(actual,out/'tool_validation')
            if compat_container:validation['optional_internal_matroska']=compatibility_container(actual,out/'internal_compatibility')
        elif actual.format in ['ass','ssa'] and not skip_render:validation['libass_representative_frames']=ass_render(source,actual,timeline,out/'render_validation')
        else:validation['optional_renderer']=dict(status='SKIPPED',reason='Not applicable or explicitly disabled')
        if loaded_anchors:
            inside=set(model['inlier_ids']) if model else {q.id for q in loaded_anchors};byid={e.id:e for e in actual.events}
            actual_anchors=[]
            for q in loaded_anchors:
                if q.source_id not in byid:raise SyncError('Actual output anchor event missing')
                actual_anchors.append(Anchor(q.id,byid[q.source_id].start,q.target,evidence=q.evidence))
            result['statistics']={}
            for label,ii in [('all',list(range(len(loaded_anchors)))),('inliers',[i for i,q in enumerate(loaded_anchors) if q.id in inside])]:
                result['statistics'][label]=dict(before=metrics(Timeline(1),loaded_anchors,ii),after_actual_file=metrics(Timeline(1),actual_anchors,ii))
        result['validation']=validation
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
        anchors_write(out/'matched_anchors.csv',loaded_anchors,model['inlier_ids'] if model else [])
        json_write(out/'validation.json',result)
