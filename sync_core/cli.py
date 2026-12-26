import argparse,json
from .timeline import SyncError

def parser():
    p=argparse.ArgumentParser(description='External subtitle synchronization. Original media read only; no final video/MKV mux functionality.')
    sub=p.add_subparsers(dest='mode',required=True)
    for mode in ['auto','analyze','retime']:
        q=sub.add_parser(mode,help='User parameters only' if mode=='retime' else 'Content-verified reference analysis')
        q.add_argument('--subtitle',required=True);q.add_argument('--video');q.add_argument('--reference');q.add_argument('--out-dir');q.add_argument('--encoding');q.add_argument('--reference-encoding');q.add_argument('--anchors');q.add_argument('--track-id',type=int)
        q.add_argument('--source-fps');q.add_argument('--target-fps');q.add_argument('--standard-scale',action='append',default=[]);q.add_argument('--scale');q.add_argument('--offset-ms');q.add_argument('--segment-review')
        q.add_argument('--compat-container',action='store_true',help='Optional internal subtitle-only .mks compatibility test, never final delivery')
        q.add_argument('--skip-video-hash',action='store_true',help='Explicitly skip full video SHA256; metadata protection only, recorded in report')
        q.add_argument('--skip-render',action='store_true',help='Explicitly skip optional representative libass frames')
    q=sub.add_parser('batch');q.add_argument('--manifest',required=True);q.add_argument('--out-dir',required=True)
    sub.add_parser('doctor',help='Read-only dependency/version inspection')
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.mode=='doctor':
            from .media import doctor
            result=doctor()
        elif args.mode=='batch':
            from .pipeline import batch
            result=batch(args.manifest,args.out_dir)
        else:
            from .pipeline import run
            result=run(args)
    except SyncError as exc:result=dict(status=exc.status,reason=str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))
    return 0 if result.get('status','PASS')=='PASS' else 2 if result['status']=='REVIEW' else 3
