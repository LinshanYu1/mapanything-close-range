"""依次运行 M0/M1/A/B/AB 测距评估、汇总及跨视角稳定性评估。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root', default='checkpoints/staged_20261127_034806/train')
    p.add_argument('--split', default='configs/local_mixed_split.json')
    p.add_argument('--name', default='staged_20261127_034806_test')
    p.add_argument('--device', choices=['mps', 'cuda', 'cpu'], default='mps')
    p.add_argument('--seed', type=int, default=443)
    p.add_argument('--dry-run', action='store_true', help='检查文件并显示命令，不加载模型')
    a = p.parse_args()
    if not a.name or Path(a.name).name != a.name or a.name in ('.', '..'):
        p.error('name 必须是一个目录名')
    split_path = ROOT / a.split
    split = json.loads(split_path.read_text())
    if not split.get('test'):
        p.error('划分文件没有 test 数据')
    for item in split['test']:
        if not (ROOT / item).is_file():
            p.error(f'测试清单不存在：{item}')
    common = ['--name', a.name, '--split', a.split, '--set', 'test',
              '--models', 'baseline', 'A', 'B', 'AB', '--weights', 'model_best.pt',
              '--device', a.device]
    fingerprints = {'split': digest(split_path), 'device': a.device, 'seed': a.seed,
                    'sizes': [2, 3], 'max_subsets': 6, 'include_full': True}
    for v in ('A', 'B', 'AB'):
        directory = ROOT / a.train_root / v
        config = directory / 'model_config.json'
        weights = directory / 'model_best.pt'
        if not weights.is_file() or not config.is_file():
            p.error(f'{v} 缺少 model_best.pt 或 model_config.json：{directory}')
        if json.loads(config.read_text())['variant'] != v:
            p.error(f'{v} 模型类型不匹配')
        common += [f'--dir-{v}', str(directory)]
        fingerprints[v] = {'weights': digest(weights), 'config': digest(config)}
    out = ROOT / 'outputs/eval' / a.name
    stages = [
        ('测距准确性：4 个模型 × 单图/多图', 'run', common + ['--modes', 'single', 'multi']),
        ('汇总测距结果', 'summarize', [str(out / 'results.csv')]),
        ('跨视角子集稳定性', 'stability', common + ['--sizes', '2', '3', '--max-subsets', '6', '--seed', str(a.seed)]),
    ]
    print(f'测试样本：{len(split["test"])}；只读取 test，不重新划分。', flush=True)
    print('M0 = baseline/single；M1 = baseline/multi。', flush=True)
    env = os.environ.copy()
    env['PYTHON_BIN'] = sys.executable
    env['PYTHONUNBUFFERED'] = '1'
    env.setdefault('HF_HOME', str(Path.home() / '.cache/huggingface'))
    env.setdefault('TORCH_HOME', str(Path.home() / '.cache/torch'))
    commands = [(label, ['bash', str(ROOT / 'scripts/local.sh'), '-u',
                         '-m', 'close_range.evaluation.' + module, *args])
                for label, module, args in stages]
    if a.dry_run:
        for label, cmd in commands:
            print(label + '\n' + shlex.join(cmd))
        return
    record = out / 'evaluation_inputs.json'
    if record.exists():
        if json.loads(record.read_text()) != fingerprints:
            p.error('权重、划分或评估设置发生变化，请用 --name 指定新目录，避免复用旧结果')
    elif out.exists() and any(out.iterdir()):
        p.error('结果目录已有未登记的结果，请用 --name 指定新目录')
    out.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(fingerprints, indent=2) + '\n')
    for i, (label, cmd) in enumerate(commands, 1):
        print(f'\n[{i}/3] 开始：{label}', flush=True)
        start = time.perf_counter()
        result = subprocess.run(cmd, cwd=ROOT, env=env)
        print(f'{label}耗时：{(time.perf_counter()-start)/60:.2f} 分钟', flush=True)
        if result.returncode:
            raise SystemExit('本阶段未完整成功，已停止。处理上面的错误后重跑本脚本，已完成的预测会复用。')
    print(f'\n全部完成：{out}\n准确性：summary.csv\n稳定性：stability/stability_summary.csv', flush=True)

if __name__ == '__main__':
    main()
