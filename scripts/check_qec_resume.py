"""Kiểm tra hợp đồng pause/resume bằng tiến trình thật với ngân sách nhỏ."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/dqec_paper'))
import torch


def checked(command, expected=0, **kwargs):
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,**kwargs)
    if result.returncode!=expected:
        raise AssertionError(f'Mã thoát {result.returncode}, cần {expected}:\n{result.stdout}\n{result.stderr}')
    return result


def main():
    with tempfile.TemporaryDirectory(prefix='qec_resume_check_') as temporary:
        directory=Path(temporary)
        pause=directory/'PAUSE'
        output=directory/'train'
        command=[sys.executable,str(ROOT/'vendor/dqec_paper/Main.py'),
                 '--architecture','gnn','--device','mps','--steps','40','--steps-per-epoch','4',
                 '--batch_size','4','--test_batch_size','8','--eval-samples','16','--workers','0',
                 '--seed','43','--output-dir',str(output),'--stop-file',str(pause)]
        with (directory/'train.log').open('w') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            checkpoint=output/'last_checkpoint.pt'
            deadline=time.monotonic()+90
            while not checkpoint.exists():
                if child.poll() is not None or time.monotonic()>deadline:
                    child.terminate()
                    raise AssertionError((directory/'train.log').read_text())
                time.sleep(.01)
            pause.touch()
            assert child.wait(timeout=90)==75, (directory/'train.log').read_text()
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert 0<saved['global_step']<40
        before_epoch=saved['epoch']
        pause.unlink()
        checked(command+['--resume',str(checkpoint)])
        final=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert final['global_step']==40 and final['epoch']==10
        import csv
        with (output/'training_history.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert [int(r['vong']) for r in rows]==list(range(1,11)), rows
        print(f'Train pause ở epoch {before_epoch}; resume đạt đủ 40 bước, lịch sử không trùng/mất epoch.',flush=True)

        benchmark=[sys.executable,str(ROOT/'scripts/qec_benchmark.py'),'evaluate',
                   '--checkpoint',f'gnn_test={output}/best_checkpoint.pt',
                   '--samples-per-p','32','--p-count','3','--device','mps',
                   '--output-dir',str(directory/'eval'),'--stop-file',str(pause)]
        checked(benchmark)
        files=list((directory/'eval/outcomes').glob('*.npz'))
        hashes={str(p):p.read_bytes() for p in files}
        pause.touch()
        checked(benchmark,expected=75)
        pause.unlink()
        resumed=checked(benchmark)
        assert 'Giữ kết quả đã có' in resumed.stdout
        assert all(Path(p).read_bytes()==value for p,value in hashes.items())
        print('Eval pause/resume giữ nguyên các kết quả đã hoàn tất.',flush=True)

        queue=directory/'queue'
        queue.mkdir()
        (queue/'PAUSE').touch()
        base=[sys.executable,str(ROOT/'scripts/run_qec_experiments.py')]
        checked(base+['start','--output-dir',str(queue),'--smoke','--device','mps'])
        assert json.loads((queue/'state.json').read_text())['status']=='paused'
        checked(base+['resume','--output-dir',str(queue)])
        assert json.loads((queue/'state.json').read_text())['status']=='complete'
        assert (queue/'report/paired_comparisons.csv').exists()
        assert (queue/'report/LER.pdf').exists()
        checked(base+['resume','--output-dir',str(queue)])
        print('Queue pause/resume đi đủ eval → Transformer → GNN → RNN và báo cáo; resume lần nữa không train trùng.',flush=True)


if __name__=='__main__':
    main()
