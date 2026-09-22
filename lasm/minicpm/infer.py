"""Execute one seven-matrix LASM candidate with pristine MiniCPM weights."""
import argparse
from pathlib import Path

from .common import AUDIO_PROMPT, read, save, group_config, group_dir, valid_generation, redact
from minicpm.common import identity
from minicpm.weights import scale_decoder_weights


def run(args):
    manifest = Path(args.manifest).resolve()
    config = read(manifest)
    if config['model_identity'] != identity(config['model']):
        raise ValueError('Model source/config changed since search manifest was created')
    expected = group_config(config, (args.modality, args.stage, args.start, args.end))
    output = group_dir(manifest.parent, (args.modality, args.stage, args.start, args.end)) / 'inference.json'
    source = read(output) if output.exists() else {'config': expected, 'records': {}}
    if source['config'] != expected:
        raise ValueError('Inference configuration changed; use a new directory')
    pending = [(i, s) for i, s in enumerate(expected['samples'])
               if not valid_generation(source['records'].get(s['id']), s)]
    if not pending:
        return
    import torch
    from minicpm.backend import Backend
    torch.set_num_threads(args.cpu_threads)
    generation = config['generation']
    backend = Backend(config['model'], args.modality, attention=generation['attention'],
                      max_slice_nums=generation['max_slice_nums'])
    count = scale_decoder_weights(backend.layers, range(args.start, args.end + 1), config['alpha'])
    source['scaling_report'] = {'scaled_tensors': count, 'alpha': config['alpha'], 'norms_scaled': False}
    save(output, source)
    for i, sample in pending:
        try:
            row = dict(sample)
            if args.modality == 'audio':
                row['instruction'] = AUDIO_PROMPT
            elif args.modality == 'vision':
                row['instruction'] = sample['question']
            response = backend.generate(row, max_new_tokens=generation['max_new_tokens'])
            source['records'][sample['id']] = {'sample': sample, 'status': 'ok', 'response': response}
            print(f'{i+1}/{len(expected["samples"])} {sample["id"]} chars={len(response)}', flush=True)
        except Exception as error:
            source['records'][sample['id']] = {'sample': sample, 'status': 'error', 'error': redact(error)}
            save(output, source)
            raise
        save(output, source)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--modality', choices=['audio', 'text', 'vision'], required=True)
    p.add_argument('--stage', choices=['stage1', 'stage2'], required=True)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--end', type=int, required=True)
    p.add_argument('--cpu-threads', type=int, default=4)
    run(p.parse_args())


if __name__ == '__main__':
    main()
