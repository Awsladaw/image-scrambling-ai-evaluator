"""Submit, inspect or resume a local GPU batch; start_gpu.cmd must be running."""
import argparse
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--status',action='store_true')
    mode.add_argument('--resume',metavar='BATCH_ID')
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    args=parser.parse_args()
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base=f'http://127.0.0.1:{config.WEB_PORT}'
    def request(path,body=None):
        req=urllib.request.Request(base+'/api'+path,data=json.dumps(body).encode() if body is not None else None,
                                   headers={'Content-Type':'application/json'},method='POST' if body is not None else 'GET')
        with client.open(req,timeout=30) as response:
            return json.load(response)
    status=request('/status')
    if args.status:
        print(json.dumps({'busy':status['busy'],'runtime':status['runtime'],
                          'job':status['active_job'] or status['latest_job']},ensure_ascii=False,indent=2))
        return
    if args.resume:
        if Path(args.resume).name!=args.resume or not args.resume.startswith('batch-'):
            raise ValueError('无效批次编号')
        path=config.RESULTS_DIR/'batches'/args.resume/'state.json'
        state=json.loads(path.read_text(encoding='utf-8'))
        spec=state['spec']
        body={k:spec[k] for k in ['source_dataset_id','epochs','batch_size','seeds']}
        body['resume_batch_id']=args.resume
    else:
        if not status.get('dataset'):
            raise ValueError('请先导入原始猫狗数据集')
        body={'source_dataset_id':status['dataset']['id'],'epochs':args.epochs,'batch_size':args.batch_size,'seeds':args.seeds}
    result=request('/batches/local',body)
    print(json.dumps({'request':body,**result,'url':base},ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:
        main()
    except urllib.error.HTTPError as exc:
        print(exc.read().decode('utf-8'),file=sys.stderr)
        raise SystemExit(1)
    except (OSError,ValueError) as exc:
        print(f'{exc}\n请确认已使用 start_gpu.cmd 启动本机GPU服务。',file=sys.stderr)
        raise SystemExit(1)
