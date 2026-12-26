import codecs,csv,hashlib,json
from dataclasses import dataclass
from pathlib import Path
from .timeline import SyncError,decimal

@dataclass(frozen=True)
class Edit:
    start:int
    end:int
    replacement:str
    reason:str

class TextSource:
    def __init__(self,path,encoding=None):
        self.path=Path(path);self.raw=self.path.read_bytes();self.bom=b''
        for bom,codec in [(codecs.BOM_UTF32_LE,'utf-32-le'),(codecs.BOM_UTF32_BE,'utf-32-be'),(codecs.BOM_UTF8,'utf-8'),(codecs.BOM_UTF16_LE,'utf-16-le'),(codecs.BOM_UTF16_BE,'utf-16-be')]:
            if self.raw.startswith(bom):self.bom=bom;self.encoding=codec;break
        else:
            self.encoding=encoding or 'utf-8'
            if b'\x00' in self.raw and not encoding:raise SyncError('Ambiguous BOM-less UTF-16/32; supply --encoding','REVIEW')
        try:self.text=self.raw[len(self.bom):].decode(self.encoding,errors='strict')
        except (UnicodeError,LookupError) as exc:raise SyncError('Cannot decode without loss; supply an explicit --encoding','REVIEW') from exc
        if self.bom+self.text.encode(self.encoding)!=self.raw:raise SyncError('Encoding does not roundtrip byte-for-byte','REVIEW')
    def apply(self,edits):
        edits=sorted(edits,key=lambda e:(e.start,e.end));parts=[];cursor=0
        for e in edits:
            if not cursor<=e.start<=e.end<=len(self.text):raise SyncError('Overlapping or invalid text patches')
            parts.extend([self.text[cursor:e.start],e.replacement]);cursor=e.end
        parts.append(self.text[cursor:]);new=''.join(parts)
        return self.bom+new.encode(self.encoding,errors='strict')

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def untouched_equal(old,new,old_edits,new_edits):
    def remove(s,ee):
        parts=[];pos=0
        for e in sorted(ee,key=lambda e:e.start):parts.append(s[pos:e.start]);pos=e.end
        return ''.join(parts)+s[pos:]
    return remove(old,old_edits)==remove(new,new_edits)

def json_write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def csv_write(path,rows,fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def anchors_write(path,anchors,inliers=()):
    rows=[dict(id=q.id,type=q.kind,source_event_id=q.source_id,reference_event_id=q.reference_id,source_seconds=str(q.source),target_seconds=str(q.target),source_ms=decimal(q.source*1000,6),target_ms=decimal(q.target*1000,6),delta_ms=decimal((q.source-q.target)*1000,6),verified=str(q.verified).lower(),confidence=q.confidence,evidence=q.evidence,inlier=q.id in inliers) for q in anchors]
    csv_write(path,rows,['id','type','source_event_id','reference_event_id','source_seconds','target_seconds','source_ms','target_ms','delta_ms','verified','confidence','evidence','inlier'])
