"""Cập nhật đường dẫn và trạng thái queue sau khi sao chép sang máy khác."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rewrite(value, old_root, new_root):
    if isinstance(value, str):
        return value.replace(old_root, new_root)
    if isinstance(value, list):
        return [rewrite(item, old_root, new_root) for item in value]
    if isinstance(value, dict):
        return {key: rewrite(item, old_root, new_root) for key, item in value.items()}
    return value


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description='Chuyển queue đã dừng sang đường dẫn project hiện tại.')
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--experiment', required=True, help='đường dẫn tương đối từ project đích')
    args = parser.parse_args()
    experiment = (ROOT / args.experiment).resolve()
    if not experiment.is_relative_to(ROOT) or str(ROOT) == args.source_root.rstrip('/'):
        parser.error('Chỉ chạy trên bản sao tại project đích, không sửa experiment nguồn.')
    state_path = experiment / 'state.json'
    state = json.loads(state_path.read_text())
    if state.get('status') == 'running' or not (experiment / 'PAUSE').exists():
        parser.error('Queue nguồn phải được dừng và có file PAUSE trước khi chuyển.')
    backup = experiment / 'migration_backup'
    backup.mkdir(exist_ok=True)
    count = 0
    for path in sorted(experiment.rglob('*.json')):
        if path.is_relative_to(backup):
            continue
        data = json.loads(path.read_text())
        changed = rewrite(data, args.source_root.rstrip('/'), str(ROOT))
        if changed != data:
            relative = path.relative_to(experiment)
            original = backup / relative
            original.parent.mkdir(parents=True, exist_ok=True)
            if not original.exists():
                original.write_bytes(path.read_bytes())
            save(path, changed)
            count += 1
    state = json.loads(state_path.read_text())
    state['migration'] = dict(source_root=args.source_root, destination_root=str(ROOT),
                              migrated_at=datetime.now(timezone.utc).isoformat(),
                              source_status=state.get('status'))
    state['runner_pid'] = None
    state['status'] = 'paused'
    state.pop('error', None)
    for entry in state['stages'].values():
        entry['child_pid'] = None
        if entry['status'] != 'complete':
            entry['status'] = 'paused'
    save(state_path, state)
    (experiment.parent / 'LATEST').write_text(str(experiment) + '\n', encoding='utf-8')
    # Không chỉnh nội dung checkpoint: giữ nguyên hash và trọng số/optimizer/scheduler.
    for manifest_path in (experiment / 'evaluations').glob('*/manifest.json'):
        manifest = json.loads(manifest_path.read_text())
        for label, model in manifest['models'].items():
            if 'checkpoint' not in model:
                continue
            path = Path(model['checkpoint'])
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != model['sha256']:
                raise ValueError(f'Checkpoint không khớp hash gốc: {label}')
    print(f'Đã chuyển {count} JSON sang {ROOT}; xóa PID nguồn; kiểm tra hash checkpoint thành công.')
    print(f'Queue sẵn sàng resume: {experiment}')


if __name__ == '__main__':
    main()
