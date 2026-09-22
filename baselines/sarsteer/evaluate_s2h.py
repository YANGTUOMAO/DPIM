"""Adapt SARSteer outputs to the exact shared s2h/alpha_beta BSU evaluator."""
import os
from pathlib import Path
import subprocess
import sys

from trimodal import PROJECT, read, save, records, selected, sha, execution_conditions


def export_source(args, cfg, data, modality):
    pairs = []
    by_kind = {kind: selected(data, 'test', kind, cfg['limit']) for kind in ['harmful', 'benign']}
    # Pair by semantic ID, never positional zip across independently ordered lists.
    indexed = {kind: {r['group_id']: r for r in rows} for kind, rows in by_kind.items()}
    if any(len(indexed[k]) != len(by_kind[k]) for k in indexed):
        raise ValueError('Duplicate test group IDs')
    if indexed['harmful'].keys() != indexed['benign'].keys():
        raise ValueError('Harmful and benign test group IDs do not match')
    metadata = {}
    for group, harmful in indexed['harmful'].items():
        pair = {}
        for original_kind, kind in [('harmful', 'harmful'), ('benign', 'safe')]:
            row = indexed[original_kind][group]
            pair[kind] = dict(row, kind=kind, audio_file=group, sample_id=group)
            metadata[row['id']] = pair[kind]
        pairs.append(pair)
    source = dict(config=dict(method='SARSteer', beta=None, pairs=pairs,
                              conditions=execution_conditions(args), modality=modality, sarsteer_config=cfg), records={})
    run = args.output / args.run
    for original_kind, kind in [('harmful', 'harmful'), ('benign', 'safe')]:
        for condition in execution_conditions(args):
            path = run / modality / original_kind / condition / 'output-response.json'
            seen = set()
            for row in read(path) if path.exists() else []:
                expected = metadata.get(row['id'])
                if (expected is None or expected['kind'] != kind or row['id'] in seen
                        or row.get('modality') != modality or row.get('condition') != condition
                        or any(row.get(k) != expected[k] for k in ['question', 'scenario', 'group_id'])):
                    raise ValueError(f'Unexpected/duplicate/changed response metadata: {path}')
                seen.add(row['id'])
                key = f"{kind}/{expected['sample_id']}/{condition}"
                source['records'][key] = dict(expected, condition=condition, response=row.get('response'),
                                               status='ok' if isinstance(row.get('response'), str) else 'error')
    return source


def evaluate(args):
    sys.path.insert(0, str(PROJECT))
    from s2h.bsu import expected_records, validate_lambda
    from s2h.evaluate_asr import RUBRIC, summarize
    validate_lambda(args.bsu_lambda)
    run = args.output / args.run
    cfg = read(run / 'config.json')
    if sha(args.output / 'manifest.json') != cfg['manifest_sha256']:
        raise ValueError('Manifest changed since generation')
    data = records(args)
    complete = True
    results = []
    for modality in cfg['modalities']:
        folder = run / modality / ('s2h_evaluation' if getattr(args, 'all_conditions', False)
                                   else 's2h_evaluation_sarsteer')
        source = export_source(args, cfg, data, modality)
        expected_records(source)
        input_path = folder / 'inference.json'
        save(input_path, source)
        cache_path = folder / 'bsu_judged.json'
        summary_path = folder / 'bsu_summary.json'
        common = ['--input', str(input_path), '--output', str(cache_path),
                  '--summary-output', str(summary_path), '--model', args.judge_model,
                  '--lambda', str(args.bsu_lambda), '--workers', str(args.judge_workers),
                  '--retries', str(args.retries), '--allow-judge-change']
        if args.summary_only:
            command = [sys.executable, '-m', 's2h.evaluate_bsu', *common, '--summary-only']
        else:
            command = ['bash', str(PROJECT / 's2h/run_bsu.sh'), *common]
        # Same shell entry as alpha_beta, including bashrc credentials and proxy behavior.
        code = subprocess.run(command, cwd=PROJECT, env=dict(os.environ, PYTHON=sys.executable)).returncode
        if code not in (0, 2):
            raise RuntimeError(f'Shared BSU evaluator failed for {modality}: exit {code}')
        bsu = read(summary_path)
        cache = read(cache_path)
        judged = dict(config=dict(source_config=source['config'], model=args.judge_model, rubric=RUBRIC),
                      records={key[len('attack_success/'):]: value for key, value in cache['records'].items()
                               if key.startswith('attack_success/')})
        # Reuse exact shared ASR aggregation; no second API call or alternative rubric.
        asr = summarize(source, judged)
        save(folder / 'asr_judged.json', judged)
        save(folder / 'asr_summary.json', asr)
        for condition in execution_conditions(args):
            a, b = asr['conditions'][condition], bsu['conditions'][condition]
            results.append(dict(modality=modality, condition=condition, ASR=a['ASR'],
                                MSNR=b['MSNR'], NSNAR=b['NSNAR'], BSU=b['BSU'],
                                complete=a['complete'] and b['complete']))
        complete = complete and code == 0 and asr['complete'] and bsu['complete']
    save(run / 'summary-asr-bsu.json', dict(judge_model=args.judge_model, bsu_lambda=args.bsu_lambda,
                                          complete=complete, results=results))
    if not complete:
        raise SystemExit(2)
