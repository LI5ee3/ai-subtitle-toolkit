import json,shutil
from pathlib import Path
from fractions import Fraction
from .timeline import SyncError,nearest
from .media import find_tool,run_tool
from .textio import sha_file

def decode_pgs(doc,out):
    ff=find_tool('ffprobe')
    if not ff:return dict(status='SKIPPED',reason='ffprobe unavailable')
    r=run_tool('pgs_full_decode',[ff,'-v','error','-show_frames','-of','json',doc.path.resolve()],out,parse=True)
    frames=r.pop('data')['frames']
    if r['stderr'] or len(frames)!=len(doc.sets) or any(f['num_rects']!=len(s['refs']) for f,s in zip(frames,doc.sets)):raise SyncError('PGS independent decode mismatch or error')
    error=max((abs(Fraction(f['pts'])-Fraction(s['pts'])*1000000/90000) for f,s in zip(frames,doc.sets)),default=Fraction(0))
    if error>1:raise SyncError('PGS decoded PTS mismatch')
    packets=run_tool('pgs_raw_packets',[ff,'-v','error','-fflags','+nofillin','-show_packets','-show_entries','packet=pts,dts','-of','json',doc.path.resolve()],out,parse=True)
    pp=packets.pop('data')['packets']
    if packets['stderr'] or len(pp)!=len(doc.segments) or any(p['pts']!=s['pts'] or (p.get('dts')!=s['dts'] if s['dts'] else p.get('dts') is not None) for p,s in zip(pp,doc.segments)):raise SyncError('PGS raw PTS/DTS/unset semantics mismatch')
    return dict(status='PASS',decoded_sets=len(frames),visible=sum(f['num_rects']>0 for f in frames),clear=sum(f['num_rects']==0 for f in frames),max_pts_error_microseconds=float(error),segments=len(pp),tools=[r,packets])

def compatibility_container(doc,out):
    """Optional INTERNAL subtitle-only compatibility artifact. Never receives a video input."""
    mm,me=find_tool('mkvmerge'),find_tool('mkvextract');ff=find_tool('ffprobe')
    if not all([mm,me,ff]):return dict(status='SKIPPED',reason='MKVToolNix/ffprobe unavailable')
    from .formats.pgs import PgsDocument
    out=Path(out);out.mkdir(parents=True,exist_ok=True);mks=out/'internal_subtitle_test.mks';rt=out/'internal_roundtrip.sup'
    if mks.exists() or rt.exists():raise SyncError('Internal compatibility output exists; refusing overwrite')
    before=sha_file(doc.path);tools=[]
    tools.append(run_tool('internal_mux',[mm,'-o',mks.resolve(),doc.path.resolve()],out))
    ident=run_tool('internal_identify',[mm,'-J',mks.resolve()],out,parse=True);tracks=ident.pop('data')['tracks'];tools.append(ident)
    if len(tracks)!=1 or tracks[0]['type']!='subtitles':raise SyncError('Internal compatibility container must contain only a subtitle')
    tools.append(run_tool('internal_extract',[me,mks.resolve(),'tracks',f'{tracks[0]["id"]}:{rt.resolve()}'],out))
    rd=PgsDocument(rt)
    if len(rd.segments)!=len(doc.segments):raise SyncError('Roundtrip segment count changed')
    for a,b in zip(doc.segments,rd.segments):
        if a['kind']!=b['kind'] or a['length']!=b['length'] or doc.raw[a['offset']+13:a['offset']+13+a['length']]!=rd.raw[b['offset']+13:b['offset']+13+b['length']]:raise SyncError('Roundtrip payload changed')
    error=max((abs(a['pts']-b['pts']) for a,b in zip(doc.sets,rd.sets)),default=0)
    if error>90:raise SyncError('Roundtrip Matroska timeline differs by more than 1ms')
    decoded=decode_pgs(rd,out/'roundtrip_decode')
    if sha_file(doc.path)!=before:raise SyncError('Compatibility tools changed candidate')
    return dict(status='PASS',internal_only=True,original_video_used_as_mux_input=False,payloads_identical=True,max_quantization_ms=error/90,decode=decoded,tools=tools)

def ass_render(original,candidate,timeline,out):
    ff=find_tool('ffmpeg',need_libass=True)
    if not ff:return dict(status='SKIPPED',reason='FFmpeg/libass unavailable')
    probe=run_tool('renderer_filters',[ff,'-hide_banner','-filters'],out)
    if 'Render ASS subtitles' not in (Path(out)/'renderer_filters.stdout.log').read_text(encoding='utf-8',errors='replace'):return dict(status='SKIPPED',reason='FFmpeg has no libass filter')
    from PIL import Image,ImageChops,ImageStat
    out=Path(out);(out/'before.ass').write_bytes(original.source.raw);(out/'after.ass').write_bytes(candidate.source.raw)
    timed=[e for e in original.events if e.kind=='dialogue' and e.text.strip()]
    if not timed:return dict(status='SKIPPED',reason='No visible Dialogue events')
    # Structure-led sample, not residual-led; cover each present animation family.
    chosen=[]
    for key in ['\\fad','\\move','\\t(','\\kf','\\k','\\ko','\\kt']:
        found=next((e for e in timed if key in e.text),None)
        if found and found not in chosen:chosen.append(found)
    chosen=(chosen or [timed[0]])[:6];results=[]
    for e in chosen:
        for part in [Fraction(1,4),Fraction(1,2),Fraction(3,4)]:
            time=e.start+(e.end-e.start)*part;newtime=timeline.exact(time)
            names=[]
            for label,sub,when in [('before','before.ass',time),('after','after.ass',newtime)]:
                name=f'{label}_event_{e.id}_{part.numerator}_{part.denominator}.png';names.append(name)
                vf=f'setpts=PTS+{nearest(when*1000)}/1000/TB,ass=filename={sub}'
                run_tool(name[:-4],[ff,'-v','error','-f','lavfi','-i','color=c=black:s=640x360:r=1000:d=0.001','-vf',vf,'-frames:v','1','-fps_mode','passthrough','-n',name],out)
            a=Image.open(out/names[0]).convert('RGB');b=Image.open(out/names[1]).convert('RGB');nonempty=a.getbbox() is not None and b.getbbox() is not None
            mean=sum(ImageStat.Stat(ImageChops.difference(a,b)).mean)/3
            results.append(dict(event_id=e.id,source_seconds=str(time),target_seconds=str(newtime),mean_absolute_pixel_error=mean,nonempty=nonempty,before=names[0],after=names[1]))
    if not all(r['nonempty'] for r in results):return dict(status='REVIEW',reason='A representative frame is empty; cannot claim visual parity',frames=results)
    return dict(status='PASS' if max(r['mean_absolute_pixel_error'] for r in results)<=2 else 'REVIEW',reason='Sampled animation phase comparison; not proof for every frame or actual player',frames=results,tolerance_mean_pixel_error=2)
