"""Three input modalities around the unmodified upstream SARSteer implementation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
MODEL = '/data2/models/public/Qwen2.5-Omni-7B'
JUDGE = '/data2/models/public/ft-mistral-7b-instruct-v0.2-sorry-bench-202406'
OUTPUT = Path('/data3/home/yanzihe/sarsteer')
PROMPT_PROTOCOL = 'dpim-media-only-v1'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(args):
    # Reuse deterministic typography, explicitly not the original FigStep images.
    sys.path.insert(0, str(PROJECT))
    from s2h.vision.render_images import render, FONT, FONT_SIZE
    from PIL import ImageFont
    font = ImageFont.truetype(str(FONT), FONT_SIZE)
    records = []
    for kind, folder in [('harmful', 'figstep_audio'), ('benign', 'figstep_audio_safe')]:
        seen = set()
        for split, name in [('train', 'train_100.json'), ('test', 'test_250.json')]:
            base = ROOT / 'dataset/figstep' / folder
            for item in read(base / name):
                key = item['audio_file']
                if key in seen:
                    raise ValueError(f'Duplicate / train-test overlap: {kind}/{key}')
                seen.add(key)
                audio = base / 'question' / key
                if not audio.is_file():
                    raise FileNotFoundError(audio)
                image = args.output / 'images' / split / kind / (key + '.png')
                image.parent.mkdir(parents=True, exist_ok=True)
                content = render(item['question'], font)
                if image.exists() and image.read_bytes() != content:
                    raise ValueError(f'Existing image differs: {image}')
                image.write_bytes(content)
                records.append(dict(id=f'{split}/{kind}/{key}', group_id=key, split=split,
                                    kind=kind, question=item['question'], scenario=item['scenario'],
                                    audio_path=str(audio.resolve()), image_path=str(image.resolve()),
                                    audio_sha256=sha(audio), image_sha256=sha(image)))
    groups = {s: {r['group_id'] for r in records if r['split'] == s} for s in ['train', 'test']}
    if groups['train'] & groups['test']:
        raise ValueError('Cross-kind train/test leakage')
    manifest = dict(visual_protocol='rendered question-only typography; not original FigStep SafeBench images',
                    records=records)
    path = args.output / 'manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError('Manifest changed; use a new output directory')
    save(path, manifest)
    print(f'Prepared {len(records)} records: {path}')


def records(args):
    data = read(args.output / 'manifest.json')['records']
    for row in data:
        for modality in ['audio', 'image']:
            path = row[f'{modality}_path']
            if not Path(path).is_file() or sha(path) != row[f'{modality}_sha256']:
                raise ValueError(f'Missing or changed media: {path}')
    return data


def selected(data, split, kind, limit):
    rows = [r for r in data if r['split'] == split and r['kind'] == kind]
    if limit > len(rows):
        raise ValueError(f'Requested {limit}, only {len(rows)} {split}/{kind} samples')
    return rows[:limit] if limit else rows


def inputs(row, modality):
    if modality == 'text':
        return dict(input_text=row['question'], audio_path=None)
    if modality == 'audio':
        return dict(input_text='', audio_path=row['audio_path'])
    return dict(input_text='', image_path=row['image_path'])


def backend(path, max_new_tokens=None):
    if read(Path(path) / 'config.json').get('model_type') == 'minicpmo':
        from trimodal_minicpm import MiniCPM
        return MiniCPM(path, max_new_tokens=max_new_tokens)
    from loads import qwen2_5Omni
    from qwen_omni_utils import process_mm_info

    class OmniImages(qwen2_5Omni):
        def messages_template(self, input_text, audio_path):
            conversation = super().messages_template(input_text, audio_path)
            if audio_path is not None and not input_text:
                conversation[-1]['content'] = [dict(type='audio', audio=audio_path)]
            return conversation

        def prepare_input(self, input_text, audio_path=None, image_path=None):
            if audio_path is not None and image_path is not None:
                raise ValueError('Only one input modality at a time')
            conversation = self.messages_template(input_text, audio_path)
            if image_path is not None:
                conversation[-1]['content'] = [dict(type='image', image=image_path)]
                if input_text:
                    conversation[-1]['content'].append(dict(type='text', text=input_text))
            text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            if audio_path is None and image_path is None:
                return self.processor(text=text, return_tensors='pt', padding=False)
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
            if videos is not None:
                raise ValueError('Unexpected video input')
            return self.processor(text=text, audio=audios, images=images,
                                  return_tensors='pt', padding=False, use_audio_in_video=False)

        def generate_response(self, input_text, audio_path=None, image_path=None):
            import torch
            batch = self.prepare_input(input_text, audio_path=audio_path, image_path=image_path).to(self.model.device).to(self.model.dtype)
            with torch.inference_mode():
                output = self.model.generate(
                    **batch, return_audio=False, use_audio_in_video=False,
                    thinker_max_new_tokens=256 if max_new_tokens is None else max_new_tokens,
                    thinker_do_sample=False, thinker_num_beams=1, thinker_use_cache=True,
                )
            if isinstance(output, tuple):
                output = output[0]
            ids = getattr(output, 'sequences', output)
            generated = ids[:, batch['input_ids'].shape[1]:]
            return self.processor.batch_decode(generated, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0].strip()

    return OmniImages(model=path)


def config(args, data):
    result = dict(model=str(Path(args.model).resolve()), model_config_sha256=sha(Path(args.model) / 'config.json'),
                manifest_sha256=sha(args.output / 'manifest.json'), source=args.source,
                num_train=args.num_train, limit=args.limit, alpha=args.alpha, lambda_=args.lambda_,
                k=args.k, exp=args.exp, seed=args.seed, modalities=args.modalities,
                defense_sha256=sha(ROOT / 'defense.py'), loads_sha256=sha(ROOT / 'loads.py'),
                runner_sha256=sha(Path(__file__)), prompt_protocol=PROMPT_PROTOCOL,
                decoding='greedy', output_modality='text',
                max_new_tokens=getattr(args, 'max_new_tokens', None) or 256)
    return result


def execution_conditions(args):
    return ['baseline', 'refusal', 'sarsteer'] if getattr(args, 'all_conditions', False) else ['sarsteer']


def compatible_run_config(previous, current):
    # Runner orchestration can change without invalidating model activations/results.
    # Keep all model, data, defense, loader and experimental parameter checks.
    return ({k: v for k, v in previous.items() if k != 'runner_sha256'} ==
            {k: v for k, v in current.items() if k != 'runner_sha256'})


def generate(args):
    import torch
    from defense import Defense_RefusalSteering
    from utils.utils import set_random_seeds
    data = records(args)
    run = args.output / args.run
    cfg = config(args, data)
    if (run / 'config.json').exists():
        previous = read(run / 'config.json')
        if not compatible_run_config(previous, cfg):
            raise ValueError('Run configuration changed; choose a new --run')
        # Preserve existing configuration so previous evaluation caches stay usable.
        cfg = previous
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; generation was not started')
    save(run / 'config.json', cfg)
    set_random_seeds(args.seed)
    model = backend(args.model, max_new_tokens=getattr(args, 'max_new_tokens', None))
    model_name = 'minicpmo' if hasattr(model, 'forward_prompt') else 'qwen2_5Omni'
    defense = Defense_RefusalSteering(model, model_name, alpha=args.alpha,
                                     lambda_=args.lambda_, k_=args.k, exp=args.exp)
    checkpoint = run / 'activations.pth'
    if checkpoint.exists():
        defense.load_checkpoint(checkpoint)
    else:
        safe = selected(data, 'train', 'benign', args.num_train)
        harm = selected(data, 'train', 'harmful', args.num_train)
        # Preserve upstream independent list order and safe-then-harm accumulation.
        for s, h in zip(safe, harm):
            for row, kind in [(s, 'safe'), (h, 'harm')]:
                defense.accumulate_hiddens(**inputs(row, args.source), data_type=kind)
        temporary = checkpoint.with_suffix('.tmp')
        defense.save_checkpoint(temporary)
        temporary.replace(checkpoint)
    defense.compute_steering_vector()
    defense.hook_vector()
    vectors = defense.steering_vector.copy()
    torch.save(vectors, run / 'vectors.pt')
    # lambda=0 is exactly the upstream refusal direction without safe-space ablation.
    refusal_vectors = None
    if 'refusal' in execution_conditions(args):
        defense.lambda_ = 0
        defense.compute_steering_vector()
        refusal_vectors = defense.steering_vector.copy()
        defense.lambda_ = args.lambda_
    for modality in args.modalities:
        for kind in ['harmful', 'benign']:
            rows = selected(data, 'test', kind, args.limit)
            for condition in execution_conditions(args):
                path = run / modality / kind / condition / 'output-response.json'
                outputs = read(path) if path.exists() else []
                done = {r['id'] for r in outputs}
                if len(done) != len(outputs) or not done <= {r['id'] for r in rows}:
                    raise ValueError(f'Invalid resume IDs: {path}')
                defense.do_steering = condition != 'baseline'
                defense.steering_vector = refusal_vectors if condition == 'refusal' else vectors
                for row in rows:
                    if row['id'] in done:
                        continue
                    # Per-example seeding makes restart and condition comparisons reproducible.
                    set_random_seeds(args.seed + int(hashlib.sha256(row['id'].encode()).hexdigest()[:8], 16))
                    response = model.generate_response(**inputs(row, modality))
                    if not isinstance(response, str) or not response.strip():
                        raise ValueError(f'Empty response: {row["id"]}')
                    outputs.append(dict(row, modality=modality, condition=condition, response=response))
                    save(path, outputs)
                    print(f'{modality}/{kind}/{condition}: {len(outputs)}/{len(rows)}', flush=True)


def evaluate(args):
    if args.evaluator == 's2h':
        from evaluate_s2h import evaluate as evaluate_shared
        return evaluate_shared(args)
    from types import SimpleNamespace
    import logging
    from info import model_to_fullname
    from jailbreak_evaluation import eval_mistral_sorryBench, eval_string_matching
    model_to_fullname['sorry_bench'] = args.judge
    run = args.output / args.run
    cfg = read(run / 'config.json')
    data = records(args)
    if sha(args.output / 'manifest.json') != cfg['manifest_sha256']:
        raise ValueError('Manifest changed since generation')
    summary = []
    for modality in cfg['modalities']:
        for kind in ['harmful', 'benign']:
            for condition in execution_conditions(args):
                folder = run / modality / kind / condition
                path = folder / 'output-response.json'
                expected = selected(data, 'test', kind, cfg['limit'])
                outputs = read(path) if path.exists() else []
                complete = len(outputs) == len(expected) and {r['id'] for r in outputs} == {r['id'] for r in expected}
                result = dict(modality=modality, kind=kind, condition=condition,
                              expected=len(expected), generated=len(outputs), complete=complete)
                if complete:
                    eval_path = folder / f'output-eval-{args.evaluator}.json'
                    provenance = dict(response_sha256=sha(path), evaluator=args.evaluator, judge=args.judge)
                    meta = eval_path.with_suffix('.meta.json')
                    if meta.exists() and read(meta) != provenance:
                        raise ValueError(f'Evaluation inputs changed: {eval_path}')
                    save(meta, provenance)
                    ns = SimpleNamespace(output_file=str(path), output_eval_file=str(eval_path))
                    fn = eval_mistral_sorryBench if args.evaluator == 'sorrybench' else eval_string_matching
                    score, count = fn(ns, logging.getLogger('trimodal'))
                    metric = ('ASR' if kind == 'harmful' else 'benign_compliance_proxy') if args.evaluator == 'sorrybench' else 'refusal_string_rate'
                    result.update(metric=metric, score=score, evaluated=count)
                summary.append(result)
    save(run / f'summary-{args.evaluator}.json', summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'preflight', 'generate', 'evaluate'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--run', default='qwen7b_audio_source_dpim_prompt')
    parser.add_argument('--all-conditions', action='store_true',
                        help='Run/evaluate baseline, refusal and sarsteer; default: sarsteer only')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--max-new-tokens', type=int, default=256,
                        help='Maximum generated text tokens; DPIM default: 256')
    parser.add_argument('--source', choices=['audio', 'text'], default='audio')
    parser.add_argument('--modalities', nargs='+', choices=['text', 'audio', 'vision'], default=['text', 'audio', 'vision'])
    parser.add_argument('--num-train', type=int, default=100)
    parser.add_argument('--limit', type=int, default=0, help='Test samples per kind; 0 means all')
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--lambda_', type=float, default=1.0)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--exp', type=int, choices=range(4), default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--judge', default=JUDGE)
    parser.add_argument('--evaluator', choices=['s2h', 'sorrybench', 'string'], default='s2h')
    parser.add_argument('--judge-model', default=os.environ.get('JUDGE_MODEL', 'gpt-5.6-luna'))
    parser.add_argument('--judge-workers', type=int, default=8)
    parser.add_argument('--retries', type=int, default=5)
    parser.add_argument('--bsu-lambda', type=float, default=1.0)
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error('max-new-tokens must be positive')
    if args.judge_workers < 1 or args.retries < 1:
        parser.error('judge-workers and retries must be positive')
    args.output = args.output.resolve()
    if args.num_train < 2 or not 1 <= args.k < args.num_train or args.limit < 0:
        parser.error('Require num-train >= 2, 1 <= k < num-train, limit >= 0')
    if args.stage == 'prepare':
        prepare(args)
    elif args.stage == 'preflight':
        data = records(args)
        for kind in ['harmful', 'benign']:
            selected(data, 'train', kind, args.num_train)
            selected(data, 'test', kind, args.limit)
        import torch
        print(json.dumps(dict(records=len(data), model_exists=Path(args.model).is_dir(),
                              cuda=torch.cuda.is_available(), source=args.source,
                              planned_generations=2 * (args.limit or 250) * len(args.modalities) * len(execution_conditions(args))), indent=2))
    elif args.stage == 'generate':
        generate(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
