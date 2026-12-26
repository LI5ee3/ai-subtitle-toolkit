from pathlib import Path
from ..timeline import SyncError

def read(path,encoding=None):
    suffix=Path(path).suffix.lower()
    if suffix=='.sup':
        from .pgs import PgsDocument
        return PgsDocument(path)
    if suffix=='.srt':
        from .srt import SrtDocument
        return SrtDocument(path,encoding)
    if suffix in ['.ass','.ssa']:
        from .ass import AssDocument
        return AssDocument(path,encoding)
    raise SyncError(f'Unsupported external subtitle format: {suffix}')
