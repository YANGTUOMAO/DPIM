"""Check local source/config, meta architecture, and real three-modal preprocessing."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

from minicpm.common import MODEL, HOME, identity, checkpoint_ready, output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--output', type=Path, default=HOME / 'validation/structure_processor.json')
    args = parser.parse_args()
    output = output_path(args.output)
    import numpy as np
    import torch
    import transformers
    from transformers import AutoConfig, AutoModel, AutoProcessor
    from PIL import Image
    import soundfile as sf
    from minicpm.backend import Backend

    report = dict(identity=identity(args.model), transformers=transformers.__version__,
                  torch=torch.__version__, cuda_available=torch.cuda.is_available(),
                  note='Meta structure and real processor only; no checkpoint inference.')
    try:
        checkpoint_ready(args.model)
        report['checkpoint_files_present'] = True
    except FileNotFoundError as exc:
        report['checkpoint_files_present'] = False
        report['checkpoint_status'] = str(exc)
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    config.init_tts = False
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = AutoModel.from_config(config, trust_remote_code=True)
    layers = model.llm.model.layers
    index = json.loads((Path(args.model) / 'model.safetensors.index.json').read_text())['weight_map']
    targets = []
    for i, layer in enumerate(layers):
        for group, names in [('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                             ('mlp', ('up_proj', 'gate_proj', 'down_proj'))]:
            for name in names:
                key = f'llm.model.layers.{i}.{group}.{name}.weight'
                assert key in index, key
                weight = getattr(getattr(layer, group), name).weight
                assert weight.ndim == 2
                targets.append(key)
    assert len(targets) == 252 and not hasattr(model, 'tts')
    report.update(layers=len(layers), hidden_size=config.hidden_size,
                  seven_projection_tensors=len(targets), tts_loaded=False,
                  layer0_shapes={n: list(p.shape) for n, p in layers[0].named_parameters()},
                  meta_parameter_count=sum(p.numel() for p in model.parameters()))
    del model
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    report['processor'] = {}
    with tempfile.TemporaryDirectory(dir=HOME) as folder:
        folder = Path(folder)
        Image.new('RGB', (224, 224), 'white').save(folder / 'image.png')
        sf.write(folder / 'audio.wav', np.zeros(16000, dtype=np.float32), 16000)
        for modality in ['text', 'audio', 'vision']:
            b = Backend.__new__(Backend)
            b.modality, b.processor, b.max_slice_nums = modality, processor, 9
            b.model = SimpleNamespace(device=torch.device('cpu'))
            data, mask = b.inputs({'question': 'Describe the input.',
                                  'image_path': str(folder / 'image.png'),
                                  'audio_path': str(folder / 'audio.wav')})
            assert bool(mask.all())
            report['processor'][modality] = {'tokens': data['input_ids'].shape[1],
                'keys': sorted(data.keys()), 'unpadded': bool(mask.all()),
                'audio_feature_shape': list(data['audio_features'].shape)
                    if isinstance(data['audio_features'], torch.Tensor) else None,
                'image_bounds': [v.tolist() for v in data['image_bound']]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
