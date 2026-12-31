"""Queue thực nghiệm tuần tự có trạng thái bền vững, pause và resume."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ORIGINALS = {
    'transformer': 'Final_Results_QECCT/toric/Code_L_4/noise_model_independent/repetition_1/20261026_145645',
    'gnn': 'Final_Results_QECCT/gnn/toric/Code_L_4/noise_model_independent/repetition_1/20261029_004341',
    'rnn': 'Final_Results_QECCT/rnn/toric/Code_L_4/noise_model_independent/repetition_1/20261028_215024',
}


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temporary,path)


def alive(pid):
    if not pid:
        return False
    result=subprocess.run(['/bin/ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
    return result.returncode==0 and str(ROOT) in result.stdout


def stage_commands(plan, folder):
    python=sys.executable
    benchmark=str(ROOT/'scripts/qec_benchmark.py')
    pause=str(folder/'PAUSE')
    common=['--samples-per-p',str(plan['samples_per_p']),'--p-count',str(plan['p_count']),
            '--eval-seed',str(plan['eval_seed']),'--device',plan['device'],'--stop-file',pause]
    initial=folder/'evaluations/seed42'
    command=[python,benchmark,'evaluate',*common,'--output-dir',str(initial)]
    for architecture,path in ORIGINALS.items():
        command+=['--checkpoint',f'{architecture}_seed42={ROOT/path}/best_checkpoint.pt']
    stages=[dict(name='eval_seed42',kind='eval',output=str(initial),command=command)]
    for architecture in ['transformer','gnn','rnn']:
        model_dir=folder/'models'/f'{architecture}_seed{plan["training_seed"]}'
        train=[python,str(ROOT/'vendor/dqec_paper/Main.py'),'--architecture',architecture,
               '--device',plan['device'],'--seed',str(plan['training_seed']),
               '--steps',str(plan['steps']),'--steps-per-epoch',str(plan['steps_per_epoch']),
               '--batch_size',str(plan['batch_size']),'--test_batch_size',str(plan['test_batch_size']),
               '--eval-samples',str(plan['validation_samples']),'--workers',str(plan['workers']),
               '--eval-every-epochs','5','--code_L','4','--noise_type','independent',
               '--repetitions','1','--output-dir',str(model_dir),'--stop-file',pause]
        stages.append(dict(name=f'train_{architecture}',kind='train',output=str(model_dir),command=train))
        eval_dir=folder/'evaluations'/f'{architecture}_seed{plan["training_seed"]}'
        evaluate=[python,benchmark,'evaluate',*common,'--output-dir',str(eval_dir),
                  '--samples-dir',str(initial/'samples'),'--checkpoint',
                  f'{architecture}_seed{plan["training_seed"]}={model_dir}/best_checkpoint.pt']
        stages.append(dict(name=f'eval_{architecture}',kind='eval',output=str(eval_dir),command=evaluate))
    return stages


def complete_artifact(stage):
    output=Path(stage['output'])
    if stage['kind']=='eval':
        manifest=output/'manifest.json'
        return manifest.exists() and json.loads(manifest.read_text()).get('status')=='complete'
    log=output/'logging.txt'
    return (output/'evaluation_final.csv').exists() and log.exists() and \
        'Đã ghi các chỉ số đánh giá cuối vào evaluation_final.csv' in log.read_text(errors='replace')


def make_report(folder):
    paths=[]
    for directory in sorted((folder/'evaluations').glob('*')):
        manifest=directory/'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text()).get('status')=='complete':
            paths.append(str(directory))
    if not paths:
        return
    with (folder/'report.log').open('a') as log:
        result=subprocess.run([sys.executable,str(ROOT/'scripts/qec_benchmark.py'),'report',
                               '--evaluations',*paths,'--output-dir',str(folder/'report')],
                              cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Xuất báo cáo thất bại; xem report.log. Các checkpoint vẫn được giữ.')


def run(folder, resume):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'queue.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Queue này đang chạy; dùng lệnh status hoặc pause.')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(),logging.FileHandler(folder/'queue.log')])
    plan=json.loads((folder/'plan.json').read_text())
    state_path=folder/'state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(created_at=now(),stages={})
    if state.get('moved_to'):
        target=state['moved_to']
        raise SystemExit(f"Workflow đã chuyển tới {target['host']}:{target['project']}; hãy resume tại máy đó.")
    state.pop('error',None)
    if resume:
        (folder/'PAUSE').unlink(missing_ok=True)
    state.update(status='running',runner_pid=os.getpid(),updated_at=now())
    atomic_json(state_path,state)

    def pause_handler(signum, frame):
        (folder/'PAUSE').touch()
        logging.info('Đã yêu cầu pause; đang chờ checkpoint cuối epoch hoặc mức p hiện tại.')
    signal.signal(signal.SIGINT,pause_handler)
    signal.signal(signal.SIGTERM,pause_handler)
    env=dict(os.environ,PYTHONUNBUFFERED='1',MPLCONFIGDIR=str(folder/'matplotlib_cache'))
    started=time.monotonic()
    try:
        for stage in stage_commands(plan,folder):
            entry=state['stages'].setdefault(stage['name'],dict(status='pending'))
            state['current_stage']=stage['name']
            if entry['status']=='complete' and complete_artifact(stage):
                logging.info('Bỏ qua job đã hoàn tất: %s',stage['name'])
                continue
            # Khi runner cũ bị đóng đột ngột, theo dõi child còn sống để tránh chạy trùng.
            if entry.get('child_pid') and alive(entry['child_pid']):
                logging.info('Đang nối lại theo dõi job còn chạy, PID=%s',entry['child_pid'])
                while alive(entry['child_pid']):
                    time.sleep(2)
            if complete_artifact(stage):
                entry.update(status='complete',completed_at=now(),child_pid=None)
                atomic_json(state_path,state)
                continue
            if (folder/'PAUSE').exists():
                state['status']='paused'
                break
            command=list(stage['command'])
            checkpoint=Path(stage['output'])/'last_checkpoint.pt'
            if stage['kind']=='train' and checkpoint.exists():
                command+=['--resume',str(checkpoint)]
            logging.info('Bắt đầu %s; log riêng: %s.log',stage['name'],stage['name'])
            with (folder/f'{stage["name"]}.log').open('a') as child_log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=child_log,
                                       stderr=subprocess.STDOUT,start_new_session=True)
                entry.update(status='running',child_pid=child.pid,command=command,started_at=now())
                atomic_json(state_path,state)
                while child.poll() is None:
                    if plan.get('max_hours') and time.monotonic()-started >= plan['max_hours']*3600:
                        (folder/'PAUSE').touch()
                    time.sleep(2)
                code=child.returncode
            entry.update(child_pid=None,return_code=code,updated_at=now())
            if code==75:
                entry['status']='paused'
                state['status']='paused'
                atomic_json(state_path,state)
                logging.info('Đã pause an toàn: %s. Dùng resume để tiếp tục.',stage['name'])
                break
            if code or not complete_artifact(stage):
                entry['status']='failed'
                state['status']='failed'
                atomic_json(state_path,state)
                raise RuntimeError(f'Job {stage["name"]} chưa hoàn tất, mã {code}; xem log riêng rồi resume.')
            entry.update(status='complete',completed_at=now())
            state['updated_at']=now()
            atomic_json(state_path,state)
            logging.info('Đã hoàn tất: %s',stage['name'])
            if stage['kind']=='eval':
                make_report(folder)
        else:
            state.update(status='complete',completed_at=now())
        atomic_json(state_path,state)
        make_report(folder)
        logging.info('Trạng thái queue: %s; báo cáo trong %s',state['status'],folder/'report')
    except Exception as error:
        state.update(status='failed',error=str(error),updated_at=now())
        atomic_json(state_path,state)
        logging.exception('Queue đã dừng vì lỗi; dữ liệu đã lưu có thể resume.')
        raise


def main():
    parser=argparse.ArgumentParser(description='Xếp lịch eval → Transformer → GNN → RNN, có pause/resume.')
    parser.add_argument('action',choices=['start','resume','pause','status'])
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='mps')
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--samples-per-p',type=int,default=100000)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--max-hours',type=float,default=None,
                        help='tùy chọn: tự yêu cầu pause sau số giờ này; chờ lưu xong epoch')
    parser.add_argument('--smoke',action='store_true',help='chạy thử toàn bộ queue với ngân sách rất nhỏ')
    args=parser.parse_args()
    folder=Path(args.output_dir).resolve()
    if args.action=='pause':
        if not (folder/'plan.json').exists():
            parser.error('Không tìm thấy plan.json của queue.')
        (folder/'PAUSE').touch()
        print('Đã gửi yêu cầu pause. Train sẽ lưu xong epoch; eval sẽ lưu xong mức p/model hiện tại.')
    elif args.action=='status':
        if not (folder/'state.json').exists():
            raise SystemExit(f'Queue chưa tạo trạng thái; xem {folder / "launcher.log"}.')
        state=json.loads((folder/'state.json').read_text())
        print('Experiment:',folder)
        print('Trạng thái:',state['status'],'; job:',state.get('current_stage','chưa bắt đầu'))
        print('Có yêu cầu pause:',(folder/'PAUSE').exists())
        if state.get('moved_to'):
            print('Workflow đã chuyển sang:',state['moved_to'])
        for name,entry in state['stages'].items():
            print(' ',name,':',entry['status'],'; PID:',entry.get('child_pid') or '-')
        if state.get('error'):
            print('Lỗi cần xử lý trước khi resume:',state['error'])
        for csv_path in sorted((folder/'models').glob('*/training_history.csv')):
            with csv_path.open() as f:
                rows=list(csv.DictReader(f))
            print(csv_path.parent.name, 'epoch đã lưu:', rows[-1]['vong'] if rows else 0,
                  'bước:', rows[-1]['buoc_cap_nhat'] if rows else 0)
    else:
        if args.action=='start':
            if (folder/'plan.json').exists():
                parser.error('Queue đã tồn tại; dùng resume để tránh ghi đè.')
            if args.seed==42:
                parser.error('Chọn seed train mới, khác seed 42 đã có.')
            for directory in ORIGINALS.values():
                if not (ROOT/directory/'best_checkpoint.pt').exists():
                    parser.error(f'Thiếu checkpoint cũ: {directory}')
            folder.mkdir(parents=True,exist_ok=True)
            smoke=args.smoke
            plan=dict(created_at=now(),device=args.device,training_seed=args.seed,
                      eval_seed=20261030,samples_per_p=32 if smoke else args.samples_per_p,
                      p_count=3 if smoke else 18,steps=2 if smoke else 100000,
                      steps_per_epoch=1 if smoke else 5000,batch_size=4 if smoke else 128,
                      test_batch_size=8 if smoke else 512,validation_samples=16 if smoke else 10000,
                      workers=0 if smoke else args.workers,max_hours=args.max_hours,smoke=smoke,
                      order=['eval_seed42','train_transformer','eval_transformer','train_gnn',
                             'eval_gnn','train_rnn','eval_rnn'])
            atomic_json(folder/'plan.json',plan)
        elif not (folder/'plan.json').exists():
            parser.error('Không tìm thấy plan.json; hãy dùng start trước.')
        run(folder,resume=args.action=='resume')


if __name__=='__main__':
    main()
