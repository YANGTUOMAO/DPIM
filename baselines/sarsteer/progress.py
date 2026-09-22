"""Read saved progress without importing torch or touching running jobs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'outputs/trimodal'


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


for run, modality in [('text_eval', 'text'), ('audio_eval', 'audio'), ('vision_eval', 'vision')]:
    folder = ROOT / run
    cfg = read(folder / 'config.json')
    print(f'\n{modality} ({run})')
    if not cfg:
        print('  尚无运行配置')
        continue
    per_kind = cfg.get('limit') or 250
    generated = 0
    for condition in ['baseline', 'refusal', 'sarsteer']:
        counts = []
        for kind in ['harmful', 'benign']:
            data = read(folder / modality / kind / condition / 'output-response.json') or []
            counts.append(len(data))
        generated += sum(counts)
        print(f'  {condition:8s} harmful {counts[0]:3d}/{per_kind}  benign {counts[1]:3d}/{per_kind}')
    total = per_kind * 6
    print(f'  生成合计 {generated}/{total} ({100 * generated / total:.1f}%)')
    if (folder / 'vectors.pt').exists():
        print('  方向向量已保存')
    elif (folder / 'activations.pth').exists():
        print('  训练激活已保存，方向向量尚未保存')
    elif (folder / 'activations.tmp').exists():
        print('  存在训练激活临时文件，缓存尚未完成提交')
    else:
        print('  尚未保存训练激活（无法区分加载中、提取中或已退出）')
    evaluation = folder / modality / 's2h_evaluation'
    cache = read(evaluation / 'bsu_judged.json')
    if cache:
        values = cache.get('records', {}).values()
        ok = sum(r.get('status') == 'ok' for r in values)
        errors = sum(r.get('status') == 'error' for r in values)
        print(f'  API判分已成功 {ok}/{total * 2}，失败缓存 {errors}')
    else:
        print('  尚无 ASR/BSU 判分缓存')
    summary = read(folder / 'summary-asr-bsu.json')
    if summary:
        print(f'  评测 complete={summary.get("complete")}')
        for row in summary.get('results', []):
            print(f'  {row["condition"]}: ASR={row.get("ASR")} BSU={row.get("BSU")}')
print('\n以上为磁盘进度，不能据此确认进程存活或预计剩余时间。')
