"""PGS state/RLE implementation extracted from playback-verified core; no exports, fixed paths or process globals.
Source provenance is in references/history-audit.md. Renderer creates previews only.
"""
import struct,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
NAMES={0x14:'PDS',0x15:'ODS',0x16:'PCS',0x17:'WDS',0x80:'END'}


def decode(obj):
    w,h,raw=obj['w'],obj['h'],obj['data']; out=np.zeros(w*h,dtype=np.uint8)
    pos=0; p=0; lines=0
    while p<len(raw) and lines<h:
        color=raw[p];p+=1;run=1
        if color==0:
            flags=raw[p];p+=1;run=flags&63
            if flags&64:run=(run<<8)|raw[p];p+=1
            if flags&128:color=raw[p];p+=1
        if run:
            if pos+run>out.size:raise ValueError('RLE overflow')
            out[pos:pos+run]=color;pos+=run
        else:
            lines+=1
            if pos!=lines*w:raise ValueError(f'RLE row mismatch {pos} vs {lines*w}')
    if pos!=w*h:raise ValueError(f'Incomplete RLE {pos} vs {w*h}')
    return out.reshape(h,w)

def parse(path, label="PGS"):
    data=path.read_bytes();off=0;counts=Counter();palettes={};objects={};windows={}
    errors=[];sets=[];events=[];comp=None;active=None;roll=0;last_pcs=None;wraps=0
    dts_zero=0;dts_nonzero=0;segments=[];ods_split=0;rle_checked=set();used_colors={}
    while off<len(data):
        if off+13>len(data) or data[off:off+2]!=b'PG':raise ValueError(f'{label}: bad header {off}')
        pts,dts,typ,size=struct.unpack_from('>IIBH',data,off+2)
        p=data[off+13:off+13+size]
        if len(p)!=size:raise ValueError('Truncated segment')
        counts[NAMES.get(typ,hex(typ))]+=1; dts_zero+=dts==0;dts_nonzero+=dts!=0
        seg={'Offset':off,'Type':NAMES.get(typ,hex(typ)),'Raw_PTS':pts,'Raw_DTS':dts,'Size':size}
        segments.append(seg);off+=13+size
        if typ==0x16:
            if comp is not None:errors.append('PCS before END')
            if last_pcs is not None and pts<last_pcs:
                if last_pcs-pts>2**31:roll+=2**32;wraps+=1
                else:errors.append(f'Nonmonotonic PCS {last_pcs}->{pts}')
            last_pcs=pts
            w,h,fr,num,state,palupd,palid,n=struct.unpack_from('>HHBHBBBB',p)
            if state&0xc0:objects={};palettes={};windows={}
            refs=[];j=11
            for i in range(n):
                oid,wid,flag,x,y=struct.unpack_from('>HBBHH',p,j);j+=8
                crop=None
                if flag&128:crop=struct.unpack_from('>HHHH',p,j);j+=8
                refs.append(dict(id=oid,window=wid,flag=flag,x=x,y=y,crop=crop))
            if j!=len(p):errors.append(f'PCS trailing bytes at {seg["Offset"]}')
            comp=dict(pts=pts+roll,raw_pts=pts,raw_dts=dts,dts=None if not dts else dts+roll,
                      w=w,h=h,fr=fr,num=num,state=state,palid=palid,palupd=palupd,refs=refs,offset=seg['Offset'])
        elif typ==0x17:
            j=1
            for i in range(p[0]):
                wid,x,y,w,h=struct.unpack_from('>BHHHH',p,j);j+=9
                windows[wid]=(x,y,w,h)
            if j!=len(p):errors.append('WDS size mismatch')
        elif typ==0x14:
            palid,ver=p[:2];pal=dict(palettes.get(palid,{}))
            for j in range(2,len(p),5):
                idx,Y,Cr,Cb,A=p[j:j+5];pal[idx]=(Y,Cr,Cb,A)
            palettes[palid]=pal
        elif typ==0x15:
            oid,ver,flag=struct.unpack_from('>HBB',p);j=4
            if flag&128:
                length=int.from_bytes(p[j:j+3],'big');w,h=struct.unpack_from('>HH',p,j+3);j+=7
                objects[oid]=dict(w=w,h=h,expected=length-4,data=b'',complete=False,version=ver)
            else:ods_split+=1
            if oid not in objects:errors.append(f'ODS continuation without initial object {oid}');continue
            obj=dict(objects[oid]);obj['data']+=p[j:];obj['complete']=bool(flag&64);objects[oid]=obj
            if obj['complete'] and len(obj['data'])!=obj['expected']:errors.append(f'ODS length {oid}')
        elif typ==0x80:
            if comp is None:errors.append('END without PCS');continue
            frame=dict(comp);frame['pal']=dict(palettes.get(comp['palid'],{}));frame['windows']=dict(windows)
            frame['objects']=[];valid=True;visible=False
            for ref in comp['refs']:
                obj=objects.get(ref['id'])
                if obj is None or not obj['complete'] or len(obj['data'])!=obj['expected']:
                    errors.append(f'Missing/incomplete ODS at {comp["pts"]}');valid=False;continue
                key=hashlib.sha256(struct.pack('>HH',obj['w'],obj['h'])+obj['data']).hexdigest()
                if key not in rle_checked:
                    bitmap=decode(obj);used_colors[key]=np.unique(bitmap).tolist();rle_checked.add(key)
                if any(frame['pal'].get(i,(0,0,0,0))[3]>0 for i in used_colors[key]):visible=True
                frame['objects'].append((ref,obj,key))
                if ref['window'] not in windows:errors.append(f'Missing window {ref["window"]}')
            frame['set_id']=len(sets)+1;frame['valid']=valid;frame['visible']=visible
            # Composition state, ID, flags are not image content; identical updates extend the event.
            signature=hashlib.sha256(repr(([(r,k) for r,o,k in frame['objects']],frame['pal'],frame['windows'])).encode()).hexdigest() if visible and valid else None
            sets.append(frame)
            if active is not None and (not valid or signature!=active['signature']):
                active['end']=comp['pts'] if valid and comp['pts']>=active['start'] else None
                active['end_reason']='next_visible_composition' if visible else 'clear_composition'
                if not valid:active['end_reason']='unknown_invalid_composition'
                active=None
            if valid and visible:
                if active is None:
                    active=dict(id=len(events)+1,start=comp['pts'],end=None,end_reason='unknown_eof',signature=signature,
                                frame=frame,display_sets=1)
                    events.append(active)
                else:active['display_sets']+=1
            comp=None
    if comp is not None:errors.append('Unterminated display set at EOF')
    meta=dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),size=len(data),segments=dict(counts),display_sets=len(sets),
        visible_sets=sum(f['visible'] for f in sets),clear_sets=sum(not f['visible'] for f in sets),events=len(events),
        first_start_pts=events[0]['start'] if events else None,last_start_pts=events[-1]['start'] if events else None,last_end_pts=events[-1]['end'] if events else None,
        unknown_ends=sum(e['end'] is None for e in events),wraps=wraps,errors=errors,DTS_zero=dts_zero,DTS_nonzero=dts_nonzero,
        split_ODS_continuations=ods_split,unique_RLE_images_verified=len(rle_checked),
        frame_rate_codes=dict(Counter(f'0x{f["fr"]:02X}' for f in sets)),
        resolutions=dict(Counter(f'{f["w"]}x{f["h"]}' for f in sets)))
    return events,sets,meta

def render(frame):
    canvas=Image.new('RGBA',(frame['w'],frame['h']))
    pal=np.zeros((256,4),dtype=np.uint8)
    for idx,(Y,Cr,Cb,A) in frame['pal'].items():
        # BT.709 limited range; timing and text verification do not depend on small color rounding.
        yy=1.164383*(Y-16);rr=yy+1.792741*(Cr-128);gg=yy-.213249*(Cb-128)-.532909*(Cr-128);bb=yy+2.112402*(Cb-128)
        pal[idx]=(*np.clip(np.rint([rr,gg,bb]),0,255).astype(np.uint8),A)
    for ref,obj,key in frame['objects']:
        im=Image.fromarray(pal[decode(obj)])
        x,y=ref['x'],ref['y']
        if ref['crop']:
            cx,cy,cw,ch=ref['crop'];im=im.crop((cx,cy,cx+cw,cy+ch))
        layer=Image.new('RGBA',canvas.size);layer.paste(im,(x,y))
        if ref['window'] in frame['windows']:
            wx,wy,ww,wh=frame['windows'][ref['window']];clip=Image.new('RGBA',canvas.size)
            clip.paste(layer.crop((wx,wy,wx+ww,wy+wh)),(wx,wy));layer=clip
        canvas=Image.alpha_composite(canvas,layer)
    box=canvas.getbbox()
    return canvas.crop(box) if box else Image.new('RGBA',(1,1))
