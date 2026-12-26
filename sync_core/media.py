import json,os,shutil,subprocess,sys
from pathlib import Path
from fractions import Fraction
from .timeline import SyncError

def _has_libass(ffmpeg_bin):
    try:
        cp=subprocess.run([str(ffmpeg_bin),'-hide_banner','-filters'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
        return b'Render ASS subtitles' in cp.stdout
    except Exception:
        return False

def find_tool(name,*,need_libass=False):
    cands=[]
    found=shutil.which(name)
    if found:cands.append(found)
    if sys.platform=='darwin' and name in ['ffmpeg','ffprobe']:
        cands.extend([f'/opt/homebrew/opt/ffmpeg-full/bin/{name}',f'/usr/local/opt/ffmpeg-full/bin/{name}',f'/opt/homebrew/bin/{name}',f'/usr/local/bin/{name}'])
    elif os.name=='nt':
        if name in ['mkvmerge','mkvextract']:
            for var in ['ProgramFiles','ProgramFiles(x86)']:
                root=os.environ.get(var)
                if root:cands.append(str(Path(root)/'MKVToolNix'/(name+'.exe')))
        elif name in ['ffmpeg','ffprobe']:
            local_app=os.environ.get('LOCALAPPDATA','')
            cands.extend([rf'C:\ffmpeg\bin\{name}.exe',rf'C:\Program Files\ffmpeg\bin\{name}.exe'])
            if local_app:cands.append(str(Path(local_app)/'Microsoft/WinGet/Links'/(name+'.exe')))
    uniq=[]
    for c in cands:
        if c and c not in uniq and Path(c).is_file():uniq.append(c)
    if need_libass and name=='ffmpeg':
        for c in uniq:
            if _has_libass(c):return c
    return uniq[0] if uniq else None

def run_tool(name,args,out,*,parse=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cp=subprocess.run([str(a) for a in args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=out)
    (out/(name+'.stdout.log')).write_bytes(cp.stdout);(out/(name+'.stderr.log')).write_bytes(cp.stderr)
    result=dict(command=[str(x) for x in args],return_code=cp.returncode,stderr=cp.stderr.decode('utf-8','replace'))
    if cp.returncode!=0:raise SyncError(name+' failed: '+result['stderr'][-1200:])
    if parse:
        try:result['data']=json.loads(cp.stdout)
        except ValueError as exc:raise SyncError(name+' did not return valid JSON') from exc
        (out/(name+'.json')).write_bytes(cp.stdout)
    return result

def inspect_video(path,out):
    ff=find_tool('ffprobe')
    if not ff:raise SyncError('ffprobe is required to inspect target video','REVIEW')
    info=run_tool('video_info',[ff,'-v','error','-show_streams','-show_format','-of','json',Path(path).resolve()],out,parse=True)['data']
    if not any(s['codec_type']=='video' for s in info['streams']):raise SyncError('Target contains no video stream')
    return info

def discover_reference(video,out,source_format,requested_track=None):
    mm,me=find_tool('mkvmerge'),find_tool('mkvextract')
    if not mm or not me:raise SyncError('MKVToolNix identification/extraction tools unavailable; supply --reference','REVIEW')
    ident=run_tool('mkv_tracks',[mm,'-J',Path(video).resolve()],out,parse=True)['data'];alltracks=[t for t in ident['tracks'] if t['type']=='subtitles']
    if requested_track is not None:
        options=[t for t in alltracks if t['id']==requested_track]
    else:
        english=[t for t in alltracks if t['properties'].get('language') in ['eng','en'] and not t['properties'].get('forced_track') and 'forced' not in t['properties'].get('track_name','').lower()]
        order=['S_HDMV/PGS','S_TEXT/UTF8','S_TEXT/ASS','S_TEXT/SSA'] if source_format=='sup' else ['S_TEXT/UTF8','S_TEXT/ASS','S_TEXT/SSA','S_HDMV/PGS']
        ranked=[]
        for t in english:
            codec=t['properties'].get('codec_id');name=t['properties'].get('track_name','').lower()
            if codec not in order:continue
            sdh=bool(t['properties'].get('hearing_impaired') or 'sdh' in name or 'hearing' in name)
            ranked.append((order.index(codec),sdh,t))
        if ranked:
            rank=min((a,b) for a,b,t in ranked);options=[t for a,b,t in ranked if (a,b)==rank]
        else:options=[]
    if len(options)!=1:raise SyncError(f'Reference track selection ambiguous/unavailable ({len(options)} candidates); inspect mkv_tracks.json and specify --track-id or --reference','REVIEW')
    t=options[0];ext={'S_HDMV/PGS':'.sup','S_TEXT/UTF8':'.srt','S_TEXT/ASS':'.ass','S_TEXT/SSA':'.ssa'}.get(t['properties'].get('codec_id'))
    if not ext:raise SyncError('Selected reference track format unsupported','REVIEW')
    path=Path(out)/('reference_track_'+str(t['id'])+ext)
    if path.exists():raise SyncError('Reference extraction output exists; use it explicitly with --reference or a new output directory')
    args=[me,str(Path(video).resolve()),'tracks',f'{t["id"]}:{path.resolve()}']
    if ext=='.sup':args+=['timestamps_v2',f'{t["id"]}:{(Path(out)/"reference_timestamps_v2.txt").resolve()}']
    run_tool('extract_reference',args,out)
    return path,dict(track=t,all_subtitle_tracks=alltracks,source='lossless MKV extraction; original absolute timestamps retained')

def verify_reference_mapping(doc,out):
    p=Path(out)/'reference_timestamps_v2.txt'
    if doc.format!='sup' or not p.exists():return dict(status='NOT_APPLICABLE',reason='External reference or text track; no raw SUP block mapping extracted')
    ticks=[Fraction(line)*90 for line in p.read_text(encoding='utf-8-sig').splitlines() if line and not line.startswith('#')]
    if len(ticks)!=len(doc.sets)+1 or any(t!=s['pts'] for t,s in zip(ticks,doc.sets)):raise SyncError('Extracted SUP PTS does not match MKV block timeline; review origin mapping','REVIEW')
    return dict(status='PASS',display_sets=len(doc.sets),max_difference_ticks=0,terminal_marker_excluded=True)

def doctor():
    versions={}
    for name in ['ffprobe','ffmpeg','mkvmerge','mkvextract']:
        p=find_tool(name)
        if p:
            cp=subprocess.run([p,'--version' if name.startswith('mkv') else '-version'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            versions[name]=dict(path=p,version=cp.stdout.decode('utf-8','replace').splitlines()[:1])
        else:versions[name]=dict(status='MISSING')
    for mod in ['numpy','PIL']:
        try:m=__import__(mod);versions[mod]=dict(version=m.__version__)
        except ImportError:versions[mod]=dict(status='MISSING')
    return dict(python=sys.version,tools=versions,media_mutation_supported=False,final_mkv_output_supported=False)
