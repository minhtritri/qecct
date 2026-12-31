"""Đánh giá chung, MWPM và báo cáo; chạy độc lập với vòng huấn luyện."""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'qec_matplotlib'))
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(ROOT / 'vendor' / 'dqec_paper'))
import numpy as np
import torch
from pymatching import Matching
from Codes import (
    CODE_FAMILIES,
    Get_toric_Code,
    ToricCode,
    get_css_matrices,
    get_stabilizer_code,
    supports_mwpm,
)
from Main import choose_device


def _make_bposd_decoder(H, p, osd_order=7, max_iter=50):
    """Build a BP-OSD decoder using ldpc (compatible with ldpc v3, v2, and v1 APIs)."""
    H_u8 = H.astype(np.uint8)
    try:
        from ldpc import BpOsdDecoder
    except ImportError:
        try:
            from ldpc import bposd_decoder
            return bposd_decoder(
                H_u8,
                error_rate=float(p),
                bp_method='ps',
                max_iter=int(max_iter),
                osd_method='osd_cs',
                osd_order=int(osd_order),
            )
        except ImportError as exc:
            raise ImportError(
                "Chưa cài gói 'ldpc' cho baseline BP-OSD. Cài bằng: pip install ldpc"
            ) from exc

    # Try ldpc v3 signatures first, then fall back to ldpc v2
    candidates = [
        dict(channel_probs=float(p), check_update='ProductSum', max_iterations=int(max_iter),
             osd_method='OSD_CS', osd_order=int(osd_order)),
        dict(channel_probs=float(p), check_update='ProductSum', max_iterations=int(max_iter),
             osd_order=int(osd_order)),
        dict(channel_probs=float(p), check_update='ProductSum', max_iterations=int(max_iter)),
        dict(error_rate=float(p), bp_method='product_sum', max_iter=int(max_iter),
             osd_method='osd_cs', osd_order=int(osd_order)),
    ]
    last_error = None
    for kwargs in candidates:
        try:
            return BpOsdDecoder(H_u8, **kwargs)
        except (TypeError, ValueError) as exc:
            last_error = exc
    raise last_error


def _decode_bposd_batch(decoder, syndrome, n_bits):
    """Decode a batch of syndromes with BP-OSD (uses batch_decode on ldpc v3 when available)."""
    if hasattr(decoder, 'batch_decode'):
        return np.asarray(decoder.batch_decode(syndrome.astype(np.uint8)), dtype=np.uint8)
    prediction = np.zeros((len(syndrome), n_bits), dtype=np.uint8)
    for row_idx in range(len(syndrome)):
        if syndrome[row_idx].any():
            prediction[row_idx] = np.asarray(decoder.decode(syndrome[row_idx]), dtype=np.uint8)
    return prediction


def _has_ldpc():
    try:
        import ldpc  # noqa: F401
        return True
    except ImportError:
        return False


def _sample_noise(rng, n_samples, n_bits, p, noise_type):
    if noise_type == 'independent':
        return (rng.random((n_samples, n_bits)) < p).astype(np.uint8)
    if noise_type == 'depolarization':
        if n_bits % 2 != 0:
            raise ValueError('Nhiễu depolarization yêu cầu số bit lỗi chẵn (2*n).')
        half = n_bits // 2
        q = p / 3.0
        u = rng.random((n_samples, half))
        x_flips = (u < q) | ((2.0 * q <= u) & (u < 3.0 * q))
        z_flips = ((q <= u) & (u < 2.0 * q)) | ((2.0 * q <= u) & (u < 3.0 * q))
        return np.hstack([x_flips, z_flips]).astype(np.uint8)
    raise ValueError(f'Chưa hỗ trợ noise_type: {noise_type}')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(temporary, path)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_hash(noise, syndrome):
    digest = hashlib.sha256()
    digest.update(noise.tobytes())
    digest.update(syndrome.tobytes())
    return digest.hexdigest()


def outcomes(noise, prediction, H, L):
    if prediction.shape != noise.shape or not np.isin(prediction, [0, 1]).all():
        raise ValueError('Dự đoán phải là ma trận bit có cùng kích thước với lỗi thật.')
    residual = noise ^ prediction.astype(np.uint8)
    logical_bad = np.any((residual @ L.T) % 2, axis=1)
    syndrome_bad = np.any((residual @ H.T) % 2, axis=1)
    return dict(logical_bad=logical_bad, syndrome_bad=syndrome_bad,
                recovery_bad=logical_bad | syndrome_bad,
                bit_errors=residual.sum(axis=1).astype(np.uint16))


def wilson(count, total):
    z = 1.959963984540054
    rate = count / total
    denominator = 1 + z*z/total
    centre = (rate + z*z/(2*total))/denominator
    half = z*math.sqrt(rate*(1-rate)/total + z*z/(4*total*total))/denominator
    return (0. if count == 0 else max(0., centre-half),
            1. if count == total else min(1., centre+half))


def metric_row(label, p, data, qubits, seconds):
    n = len(data['logical_bad'])
    row = dict(model=label, p=float(p), samples=n,
               BER=float(data['bit_errors'].sum() / (n*qubits)),
               inference_seconds=float(seconds))
    for key, field in [('logical_bad', 'LER'), ('syndrome_bad', 'syndrome_mismatch'),
                       ('recovery_bad', 'recovery_failure')]:
        count = int(data[key].sum())
        row[field] = count/n
        row[field+'_count'] = count
        row[field+'_ci_low'], row[field+'_ci_high'] = wilson(count, n)
    return row


def paired_row(a, b, p, x, y):
    delta = x.astype(np.float64) - y.astype(np.float64)
    mean = float(delta.mean())
    variance_of_mean = float(delta.var(ddof=1)/len(delta)) if len(delta)>1 else 0.
    half = 1.959963984540054 * math.sqrt(variance_of_mean)
    return dict(model_a=a, model_b=b, p=p, samples=len(delta),
                LER_a_minus_b=mean, ci_low=max(-1., mean-half), ci_high=min(1., mean+half),
                discordant_samples=int(np.count_nonzero(delta)),
                variance_of_mean=variance_of_mean)


def load_model(path, device, code_type, code_L, noise_type='independent'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    saved = checkpoint['args']
    if (saved.get('code_type', 'toric') != code_type
            or saved.get('code_L', 4) != code_L
            or saved.get('noise_type', 'independent') != noise_type
            or saved.get('repetitions', 1) != 1):
        raise ValueError(
            f"Checkpoint không khớp cấu hình đánh giá: mong đợi "
            f"({code_type}, L={code_L}, noise={noise_type}, rep=1), "
            f"nhận ({saved.get('code_type', 'toric')}, L={saved.get('code_L', 4)}, "
            f"noise={saved.get('noise_type', 'independent')}, rep={saved.get('repetitions', 1)})."
        )
    architecture = saved.get('architecture', 'transformer')
    H, L = get_stabilizer_code(code_type, code_L, full_H=(noise_type == 'depolarization'))
    code = SimpleNamespace(n=H.shape[1], pc_matrix=torch.tensor(np.asarray(H)).long(),
                           logic_matrix=torch.tensor(np.asarray(L)).long())
    params = dict(N_dec=6, d_model=128, h=16, no_g=0, no_mask=0)
    params.update(saved)
    params['code'] = code
    args = SimpleNamespace(**params)
    if architecture == 'transformer':
        from Model import ECC_Transformer
        model = ECC_Transformer(args)
    elif architecture == 'rnn':
        from Model_RNN import ECC_RNN
        model = ECC_RNN(args)
    elif architecture == 'gnn':
        from Model_GNN import ECC_GNN
        model = ECC_GNN(args)
    else:
        raise ValueError(f'Kiến trúc chưa hỗ trợ: {architecture}')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    metadata = dict(architecture=architecture, training_seed=saved.get('seed', 42),
                    epoch=int(checkpoint['epoch']), global_step=int(checkpoint['global_step']),
                    parameters=sum(p.numel() for p in model.parameters()),
                    checkpoint=str(Path(path).resolve()), sha256=file_hash(path))
    history_path = Path(path).parent/'training_history.csv'
    metadata['training_budget'] = saved.get('steps', metadata['global_step'])
    metadata['completed_training_updates'] = metadata['global_step']
    metadata['training_seconds'] = 0.
    if history_path.exists():
        with history_path.open() as f:
            history = list(csv.DictReader(f))
        if history:
            metadata['completed_training_updates'] = int(history[-1]['buoc_cap_nhat'])
        metadata['history_path'] = str(history_path.resolve())
    log_path = Path(path).parent/'logging.txt'
    if log_path.exists():
        metadata['training_seconds'] = sum(float(x) for x in re.findall(
            r'Thời gian vòng \d+: ([\d.]+) giây', log_path.read_text(errors='replace')))
    return model, metadata


def check_pause(path):
    if path and Path(path).exists():
        print('Đã tạm dừng đánh giá; các mức p/model đã xong được giữ để resume.', flush=True)
        raise SystemExit(75)


def _resolve_baselines(requested, H):
    can_mwpm = supports_mwpm(H)
    if requested == 'auto':
        chosen = []
        if can_mwpm:
            chosen.append('MWPM')
        if _has_ldpc():
            chosen.append('BP_OSD')
        return chosen
    if requested == 'none':
        return []
    chosen = []
    for token in requested.split(','):
        name = token.strip().lower()
        if not name:
            continue
        if name == 'mwpm':
            if not can_mwpm:
                raise ValueError('Mã stabilizer này có qubit bậc > 2 nên không hỗ trợ MWPM chuẩn; hãy dùng BP_OSD.')
            chosen.append('MWPM')
        elif name in ('bposd', 'bp_osd', 'bp-osd'):
            if not _has_ldpc():
                raise ImportError("Đã yêu cầu BP_OSD nhưng chưa cài 'ldpc'. Cài bằng: pip install ldpc")
            chosen.append('BP_OSD')
        else:
            raise ValueError(f'Baseline chưa hỗ trợ: {token}')
    return list(dict.fromkeys(chosen))


def evaluate(args):
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    code_type = args.code_type
    noise_type = args.noise_type
    H, L = (np.asarray(a, dtype=np.uint8) for a in get_stabilizer_code(
        code_type, args.code_L, full_H=(noise_type == 'depolarization')
    ))
    device = choose_device(args.device)
    baselines = _resolve_baselines(args.baselines, H)
    reserved = {'MWPM', 'BP_OSD'}
    models, metadata = {}, {}
    for specification in (args.checkpoint or []):
        label, path = specification.split('=', 1)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', label) or label in reserved or label in models:
            raise ValueError('Tên model phải duy nhất, không trùng MWPM/BP_OSD và chỉ chứa chữ, số, gạch nối hoặc gạch dưới.')
        models[label], metadata[label] = load_model(path, device, code_type, args.code_L, noise_type)
    for b in baselines:
        metadata[b] = dict(architecture=b.lower(), training_seed=None, parameters=0)
    if not models and not baselines:
        raise ValueError('Không có model hoặc baseline nào để đánh giá. Truyền --checkpoint hoặc cài ldpc cho BP_OSD.')
    p_low = 0.05 if noise_type == 'depolarization' else 0.01
    probabilities = np.linspace(p_low, 0.2, args.p_count).tolist()
    identity = dict(version=2, code_type=code_type, code_L=args.code_L,
                    noise=noise_type, repetitions=1,
                    samples_per_p=args.samples_per_p, eval_seed=args.eval_seed,
                    probabilities=probabilities, models=metadata,
                    H_sha256=hashlib.sha256(H.tobytes()).hexdigest(),
                    L_sha256=hashlib.sha256(L.tobytes()).hexdigest())
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError('Cấu hình đánh giá không khớp thư mục có sẵn; hãy dùng thư mục mới.')
    versions = dict(numpy=np.__version__, torch=torch.__version__,
                    pymatching=version('pymatching'), matplotlib=version('matplotlib'))
    if _has_ldpc():
        versions['ldpc'] = version('ldpc')
    manifest = dict(identity, status='running', device=str(device),
                    evaluator_sha256=file_hash(__file__), versions=versions)
    atomic_json(manifest_path, manifest)
    metrics = []
    for index, p in enumerate(probabilities):
        check_pause(args.stop_file)
        sample_path = Path(args.samples_dir or output / 'samples') / f'p_{index:02d}.npz'
        if sample_path.exists():
            with np.load(sample_path, allow_pickle=False) as data:
                noise, syndrome = data['noise'], data['syndrome']
                if (float(data['p']) != p or int(data['eval_seed']) != args.eval_seed
                        or noise.shape != (args.samples_per_p, H.shape[1])):
                    raise ValueError('Tập mẫu có sẵn không khớp cấu hình.')
        else:
            if args.samples_dir:
                raise FileNotFoundError(f'Thiếu tập mẫu chung: {sample_path}')
            rng = np.random.default_rng(np.random.SeedSequence([args.eval_seed, index]))
            noise = _sample_noise(rng, args.samples_per_p, H.shape[1], p, noise_type)
            syndrome = (noise @ H.T) % 2
            save_arrays(sample_path, noise=noise, syndrome=syndrome, p=np.array(p),
                        eval_seed=np.array(args.eval_seed))
        if not np.array_equal(syndrome, (noise @ H.T) % 2):
            raise ValueError('Syndrome trong tập mẫu không tương ứng với ma trận H.')
        digest = sample_hash(noise, syndrome)
        p_eff = (2.0 * p / 3.0) if noise_type == 'depolarization' else p
        for label in [*models, *baselines]:
            check_pause(args.stop_file)
            result_path = output / 'outcomes' / f'{label}_p_{index:02d}.npz'
            if result_path.exists():
                with np.load(result_path, allow_pickle=False) as saved:
                    if str(saved['sample_hash']) != digest:
                        raise ValueError('Kết quả cũ không thuộc cùng tập mẫu.')
                    result = {k: saved[k] for k in ('logical_bad', 'syndrome_bad', 'recovery_bad', 'bit_errors')}
                    elapsed = float(saved['inference_seconds'])
                print(f'Giữ kết quả đã có: {label}, p={p:.5f}', flush=True)
            else:
                if device.type == 'mps':
                    torch.mps.synchronize()
                elif device.type == 'cuda':
                    torch.cuda.synchronize()
                start = time.monotonic()
                if label == 'MWPM':
                    matching = Matching.from_check_matrix(H, weights=math.log((1 - p_eff) / p_eff))
                    prediction = matching.decode_batch(syndrome).astype(np.uint8)
                elif label == 'BP_OSD':
                    decoder = _make_bposd_decoder(H, p_eff, osd_order=args.osd_order)
                    prediction = _decode_bposd_batch(decoder, syndrome, H.shape[1])
                else:
                    pieces = []
                    model = models[label]
                    with torch.inference_mode():
                        for offset in range(0, len(noise), args.batch_size):
                            signs = 1 - 2 * syndrome[offset:offset + args.batch_size].astype(np.float32)
                            s = torch.from_numpy(signs).to(device)
                            logits = model(torch.ones((len(s), H.shape[1]), device=device), s)
                            values = logits.cpu().numpy()
                            model.magnitude_pred.clear()
                            if not np.isfinite(values).all() or np.any(values == 0):
                                raise ValueError('Logit không hữu hạn hoặc có hòa ở 0; cần kiểm tra phép nhị phân hóa.')
                            # Tương đương sign_to_bin(sign(-logits)) trong Main.py.
                            pieces.append((values > 0).astype(np.uint8))
                    prediction = np.concatenate(pieces)
                if device.type == 'mps':
                    torch.mps.synchronize()
                elif device.type == 'cuda':
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                result = outcomes(noise, prediction, H, L)
                if label in ('MWPM', 'BP_OSD') and result['syndrome_bad'].any():
                    raise AssertionError(f'{label} trả về correction không khớp syndrome.')
                save_arrays(result_path, **result, sample_hash=np.array(digest),
                            inference_seconds=np.array(elapsed))
            row = metric_row(label, p, result, H.shape[1], elapsed)
            metrics.append(row)
            write_csv(output / 'metrics.csv', metrics)
            print(f"{label}, p={p:.5f}: LER={row['LER']:.5f}, "
                  f"syndrome chưa khớp={row['syndrome_mismatch']:.5f}", flush=True)
    manifest['status'] = 'complete'
    atomic_json(manifest_path, manifest)
    print(f'Đánh giá hoàn tất: {output}', flush=True)


def report(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_info, entries, manifests = {}, {}, []
    reference = None
    for folder in map(Path, args.evaluations):
        if not (folder/'manifest.json').exists():
            continue
        manifest = json.loads((folder/'manifest.json').read_text())
        if manifest['status'] != 'complete':
            continue
        signature = {k: manifest.get(k, 'toric' if k == 'code_type' else None)
                     for k in ('code_type', 'code_L', 'noise', 'repetitions',
                               'samples_per_p', 'eval_seed', 'probabilities', 'H_sha256', 'L_sha256')}
        if reference is not None and reference != signature:
            raise ValueError('Các lượt đánh giá không dùng cùng thiết lập dữ liệu.')
        reference = signature
        manifests.append(str(folder.resolve()))
        for label, info in manifest['models'].items():
            previous = {k:v for k,v in model_info.get(label,{}).items() if k != 'outcome_dir'}
            if label in model_info and previous != info:
                raise ValueError(f'Tên model bị trùng giữa hai checkpoint: {label}')
            model_info[label] = dict(info)
        with (folder/'metrics.csv').open() as f:
            for row in csv.DictReader(f):
                entries[(row['model'],float(row['p']))] = row
        for label in manifest['models']:
            model_info[label]['outcome_dir'] = str(folder/'outcomes')
    if reference is None:
        raise ValueError('Chưa có lượt đánh giá hoàn tất để tổng hợp.')
    probabilities = reference['probabilities']
    labels = sorted(model_info)
    paired = []
    pair_groups = {}
    for index, p in enumerate(probabilities):
        cached = {}
        hashes = set()
        for label in labels:
            path = Path(model_info[label]['outcome_dir'])/f'{label}_p_{index:02d}.npz'
            with np.load(path, allow_pickle=False) as data:
                hashes.add(str(data['sample_hash']))
                cached[label] = data['logical_bad']
        if len(hashes) != 1:
            raise ValueError('So sánh cặp phải dùng chính xác cùng mẫu lỗi.')
        for a,b in itertools.combinations(labels,2):
            row = paired_row(a,b,p,cached[a],cached[b])
            paired.append(row)
            pair_groups.setdefault((a,b),[]).append(row)
    for (a,b), rows in pair_groups.items():
        mean = float(np.mean([r['LER_a_minus_b'] for r in rows]))
        variance = sum(r['variance_of_mean'] for r in rows)/len(rows)**2
        half = 1.959963984540054*math.sqrt(variance)
        paired.append(dict(model_a=a,model_b=b,p='macro',samples=reference['samples_per_p']*len(rows),
                           LER_a_minus_b=mean,ci_low=mean-half,ci_high=mean+half,
                           discordant_samples=sum(r['discordant_samples'] for r in rows),
                           variance_of_mean=variance))
    write_csv(output/'paired_comparisons.csv',paired)
    write_csv(output/'metrics_all.csv',entries.values())
    summaries=[]
    for label in labels:
        info=model_info[label]
        rows=[entries[(label,p)] for p in probabilities]
        summaries.append(dict(model=label,architecture=info['architecture'],training_seed=info.get('training_seed'),
                              global_step=info.get('global_step',0),parameters=info['parameters'],
                              completed_training_updates=info.get('completed_training_updates',0),
                              training_seconds=info.get('training_seconds',0),
                              mean_LER=float(np.mean([float(r['LER']) for r in rows])),
                              mean_BER=float(np.mean([float(r['BER']) for r in rows])),
                              mean_syndrome_mismatch=float(np.mean([float(r['syndrome_mismatch']) for r in rows])),
                              mean_recovery_failure=float(np.mean([float(r['recovery_failure']) for r in rows])),
                              inference_seconds=sum(float(r['inference_seconds']) for r in rows)))
    write_csv(output/'model_summary.csv',summaries)
    grouped=[]
    for architecture in sorted({r['architecture'] for r in summaries}):
        subset=[r for r in summaries if r['architecture']==architecture]
        values=[r['mean_LER'] for r in subset]
        grouped.append(dict(architecture=architecture,seeds=len(values),mean_LER=float(np.mean(values)),
                            min_LER=min(values),max_LER=max(values),
                            std_across_seeds=float(np.std(values,ddof=1)) if len(values)>1 else ''))
    write_csv(output/'architecture_summary.csv',grouped)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for label,info in model_info.items():
        if not info.get('history_path'):
            continue
        with Path(info['history_path']).open() as f:
            history=list(csv.DictReader(f))
        for ax,field,title in zip(axes,['train_LER','validation_mean_LER'],['Train LER','Validation LER']):
            available=[r for r in history if r.get(field)]
            ax.plot([int(r['buoc_cap_nhat']) for r in available],
                    [float(r[field]) for r in available],label=label,marker='.')
            ax.set(xlabel='Bước cập nhật',ylabel='LER',title=title)
            ax.grid(alpha=.25)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/'training_curves.png',dpi=180)
    fig.savefig(output/'training_curves.pdf')
    plt.close(fig)
    for field,title in [('LER','LER theo cách tính trong paper'),('syndrome_mismatch','Tỷ lệ correction chưa khớp syndrome'),
                        ('recovery_failure','Tỷ lệ chưa khôi phục về đúng không gian mã')]:
        fig,ax=plt.subplots(figsize=(9,5))
        for label in labels:
            rows=[entries[(label,p)] for p in probabilities]
            values=np.array([float(r[field]) for r in rows])
            ax.plot(probabilities,values,label=label,marker='.',linewidth=1.3)
            ax.fill_between(probabilities,[float(r[field+'_ci_low']) for r in rows],
                            [float(r[field+'_ci_high']) for r in rows],alpha=.10)
        ax.set(xlabel='p — xác suất lỗi vật lý',ylabel='Tỷ lệ lỗi',title=title)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output/f'{field}.png',dpi=180)
        fig.savefig(output/f'{field}.pdf')
        plt.close(fig)
    code_label = f"{reference.get('code_type', 'toric').upper()} L/d/n={reference['code_L']}"
    noise_label = 'nhiễu depolarizing (X+Z)' if reference['noise'] == 'depolarization' else 'nhiễu độc lập'
    lines=['# Báo cáo thực nghiệm QEC','',
           f"{code_label}; {noise_label}; syndrome lý tưởng; {reference['samples_per_p']:,} mẫu mỗi p.",
           'Cùng mẫu lỗi cho mọi decoder. Khoảng tin cậy 95% của tỷ lệ dùng Wilson; so sánh cặp dùng sai khác trên từng mẫu.',
           'Khoảng tin cậy đánh giá chỉ mô tả nhiễu lấy mẫu, không thay thế độ biến thiên giữa các seed train.','',
           '| Model | Bước train hoàn tất | Giờ train | LER trung bình | BER trung bình | Syndrome chưa khớp | Khôi phục thất bại |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['model']} | {r['completed_training_updates']} | {r['training_seconds']/3600:.2f} | {r['mean_LER']:.4%} | {r['mean_BER']:.4%} | {r['mean_syndrome_mismatch']:.4%} | {r['mean_recovery_failure']:.4%} |")
    lines.extend(['','LER là tỷ lệ sai ít nhất một nhãn logic. Chỉ số khôi phục thất bại tính cả syndrome còn khác 0.',
                  'BER có thể khác 0 dù correction tương đương qua stabilizer và khôi phục thành công.',
                  'Các số trung bình gán trọng số bằng nhau cho từng mức p, không phải tỷ lệ lỗi của một thiết bị thực.',
                  'Hai seed là bằng chứng ban đầu; một seed chưa cho biết độ biến thiên do huấn luyện.',
                  'Thời gian inference gồm xử lý batch và truyền dữ liệu; không phải phép đo độ trễ sửa lỗi thời gian thực.','',
                  '![LER](LER.png)','', '![Syndrome](syndrome_mismatch.png)','',
                  '![Khôi phục](recovery_failure.png)','', '![Lịch sử train](training_curves.png)'])
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    atomic_json(output/'sources.json',dict(evaluations=manifests,models=model_info))
    print(f'Đã tạo báo cáo: {output / "report.md"}',flush=True)


def compare_codes(args):
    """Tổng hợp so sánh chéo nhiều họ mã stabilizer từ các thư mục report đã có."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for report_dir in map(Path, args.reports):
        summary_csv = report_dir / 'model_summary.csv'
        sources_json = report_dir / 'sources.json'
        if not summary_csv.exists():
            continue
        code_tag = report_dir.parent.name if report_dir.name == 'report' else report_dir.name
        code_type, code_L, noise = code_tag, '', 'independent'
        if sources_json.exists():
            src = json.loads(sources_json.read_text())
            evals = src.get('evaluations', [])
            if evals and (Path(evals[0]) / 'manifest.json').exists():
                m = json.loads((Path(evals[0]) / 'manifest.json').read_text())
                code_type = m.get('code_type', 'toric')
                code_L = m.get('code_L', '')
                noise = m.get('noise', 'independent')
                code_tag = f"{code_type}_{code_L}_{noise}"
        with summary_csv.open() as f:
            for r in csv.DictReader(f):
                rows.append(dict(
                    code_tag=code_tag,
                    code_type=code_type,
                    code_L=code_L,
                    noise=noise,
                    model=r['model'],
                    architecture=r['architecture'],
                    mean_LER=float(r['mean_LER']),
                    mean_BER=float(r['mean_BER']),
                    inference_seconds=float(r['inference_seconds']),
                ))
    if not rows:
        raise ValueError('Không tìm thấy model_summary.csv nào trong các thư mục --reports.')
    write_csv(output / 'cross_code_summary.csv', rows)

    # Grouped bar chart: mean_LER by (code_tag, architecture)
    code_tags = list(dict.fromkeys(r['code_tag'] for r in rows))
    archs = sorted({r['architecture'] for r in rows})
    fig, ax = plt.subplots(figsize=(max(9, 2.2 * len(code_tags)), 5))
    x = np.arange(len(code_tags))
    width = 0.8 / max(1, len(archs))
    for i, arch in enumerate(archs):
        vals = []
        for tag in code_tags:
            matched = [r['mean_LER'] for r in rows if r['code_tag'] == tag and r['architecture'] == arch]
            vals.append(float(np.mean(matched)) if matched else np.nan)
        ax.bar(x + (i - (len(archs) - 1) / 2) * width, vals, width=width, label=arch.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(code_tags, rotation=20, ha='right')
    ax.set(ylabel='Mean LER', title='So sánh LER trung bình giữa các họ mã Stabilizer')
    ax.grid(axis='y', alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'cross_code_LER.png', dpi=180)
    fig.savefig(output / 'cross_code_LER.pdf')
    plt.close(fig)

    lines = [
        '# So sánh chéo nhiều họ mã Stabilizer', '',
        '| Mã Stabilizer | Kiến trúc | Model | Mean LER | Mean BER | Inference (s) |',
        '|---|---|---|---:|---:|---:|',
    ]
    for r in rows:
        lines.append(
            f"| {r['code_tag']} | {r['architecture']} | {r['model']} | "
            f"{r['mean_LER']:.4%} | {r['mean_BER']:.4%} | {r['inference_seconds']:.2f} |"
        )
    lines.extend(['', '![Cross-code LER](cross_code_LER.png)'])
    (output / 'cross_code_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Đã tạo báo cáo so sánh liên mã: {output / "cross_code_report.md"}', flush=True)


def verify(args):
    # Kiểm chứng toàn bộ 4 họ mã stabilizer: toric, surface, color, bb
    test_codes = [
        ('toric', 4), ('toric', 6),
        ('surface', 3), ('surface', 5),
        ('color', 3), ('color', 5),
        ('bb', 18), ('bb', 36), ('bb', 72),
    ]
    for family, param in test_codes:
        Hx, Hz, Lx, Lz = get_css_matrices(family, param)
        assert not ((Hx @ Hz.T) % 2).any(), f'{family}({param}): Hx @ Hz.T != 0'
        assert not ((Hz @ Lx.T) % 2).any(), f'{family}({param}): Hz @ Lx.T != 0'
        assert not ((Hx @ Lz.T) % 2).any(), f'{family}({param}): Hx @ Lz.T != 0'
        k = Lx.shape[0]
        assert np.array_equal((Lx @ Lz.T) % 2, np.eye(k, dtype=np.uint8)), f'{family}({param}): Lx @ Lz.T != I_k'
        H, L = (np.asarray(a, dtype=np.uint8) for a in get_stabilizer_code(family, param, full_H=False))
        noise = np.vstack([np.zeros((1, H.shape[1]), dtype=np.uint8), np.eye(H.shape[1], dtype=np.uint8)])
        if supports_mwpm(H):
            prediction = Matching.from_check_matrix(H).decode_batch((noise @ H.T) % 2)
            assert not outcomes(noise, prediction, H, L)['recovery_bad'].any(), f'MWPM lỗi trên {family}({param})'
        if _has_ldpc() and H.shape[1] <= 36:
            dec = _make_bposd_decoder(H, 0.05)
            syn = (noise @ H.T) % 2
            pred = _decode_bposd_batch(dec, syn, H.shape[1])
            assert not outcomes(noise, pred, H, L)['recovery_bad'].any(), f'BP-OSD lỗi trên {family}({param})'

    H, L = (a.astype(np.uint8) for a in Get_toric_Code(4))
    stabilizers = ToricCode(4).flatXflips2Zstab.astype(np.uint8)
    zeros = np.zeros_like(stabilizers)
    stabilizer_result = outcomes(zeros, stabilizers, H, L)
    assert not stabilizer_result['recovery_bad'].any() and stabilizer_result['bit_errors'].any()
    low, high = wilson(0, 100)
    assert low == 0 and 0 < high < .1
    print(f'Đã kiểm chứng thành công {len(test_codes)} mã stabilizer (Toric, Surface, Color, BB qLDPC), MWPM, và Wilson CI.', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Đánh giá chung các decoder QEC và baseline cổ điển (MWPM, BP-OSD).')
    sub = parser.add_subparsers(dest='command', required=True)
    e = sub.add_parser('evaluate')
    e.add_argument('--checkpoint', action='append', default=[], help='tên=đường_dẫn_checkpoint (có thể bỏ trống để chạy riêng baseline)')
    e.add_argument('--output-dir', required=True)
    e.add_argument('--samples-per-p', type=int, default=100000)
    e.add_argument('--eval-seed', type=int, default=20261030)
    e.add_argument('--p-count', type=int, default=18)
    e.add_argument('--code-type', dest='code_type', choices=list(CODE_FAMILIES), default='toric')
    e.add_argument('--code-L', dest='code_L', type=int, default=4)
    e.add_argument('--noise-type', dest='noise_type', choices=['independent', 'depolarization'], default='independent')
    e.add_argument('--baselines', default='auto', help='auto, none, hoặc danh sách phân tách dấu phẩy: mwpm,bposd')
    e.add_argument('--osd-order', dest='osd_order', type=int, default=7)
    e.add_argument('--batch-size', type=int, default=512)
    e.add_argument('--device', choices=['cpu', 'mps', 'cuda', 'auto'], default='auto')
    e.add_argument('--samples-dir')
    e.add_argument('--stop-file')
    r = sub.add_parser('report')
    r.add_argument('--evaluations', nargs='+', required=True)
    r.add_argument('--output-dir', required=True)
    c = sub.add_parser('compare-codes')
    c.add_argument('--reports', nargs='+', required=True, help='Các thư mục report/ của từng mã stabilizer')
    c.add_argument('--output-dir', required=True)
    sub.add_parser('verify')
    args = parser.parse_args()
    if args.command == 'evaluate':
        if min(args.samples_per_p, args.batch_size, args.code_L) < 1 or args.p_count < 2:
            parser.error('Số mẫu, batch, L phải dương và số mức p ít nhất là 2.')
        evaluate(args)
    elif args.command == 'report':
        report(args)
    elif args.command == 'compare-codes':
        compare_codes(args)
    else:
        verify(args)


if __name__=='__main__':
    main()
