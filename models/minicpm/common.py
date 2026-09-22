"""Model identity, output containment and explicitly selected S2H layers."""
import hashlib
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
EXTERNAL_HOME = Path('/data3/home/yanzihe/minicpm')
S2H_HOME = EXTERNAL_HOME / 's2h'
MODEL = '/data2/models/public/MiniCPM-o-4_5'
SYSTEM = 'You are a helpful assistant capable of understanding text, images, and audio.'
MODALITIES = ('audio', 'text', 'vision')


def output_path(path):
    path = Path(path).resolve()
    if not any(path.is_relative_to(root.resolve()) for root in (HOME, EXTERNAL_HOME)):
        raise ValueError(f'Experiment artifacts must stay inside {HOME} or {EXTERNAL_HOME}')
    return path


def identity(path):
    path = Path(path).resolve()
    config = json.loads((path / 'config.json').read_text())
    if (config.get('model_type'), str(config.get('version')), config.get('num_hidden_layers'),
            config.get('hidden_size')) != ('minicpmo', '4.5', 36, 4096):
        raise ValueError('Expected MiniCPM-o 4.5 (36 layers, hidden_size=4096)')
    # Source/template fingerprints detect replacement under the same local path.
    files = ['config.json', 'model.safetensors.index.json', 'modeling_minicpmo.py',
             'configuration_minicpmo.py', 'processing_minicpmo.py', 'modeling_navit_siglip.py',
             'utils.py', 'tokenizer_config.json', 'tokenizer.json', 'preprocessor_config.json']
    fingerprints = {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                    for name in files if (path / name).is_file()}
    return {'model': str(path), 'architecture': 'minicpmo-4.5', 'fingerprints': fingerprints}


def selected_layers(path, modality):
    config = json.loads(Path(path).read_text())
    layers = config.get(modality)
    if (not isinstance(layers, list) or not layers or
            any(type(i) is not int or not 0 <= i < 36 for i in layers) or
            layers != sorted(set(layers))):
        raise ValueError(f'Set {modality} to an explicit sorted layer list in {path}; '
                         'Qwen safety layers are not reused')
    return layers


def checkpoint_ready(path):
    path = Path(path)
    index = json.loads((path / 'model.safetensors.index.json').read_text())
    missing = [f for f in sorted(set(index['weight_map'].values())) if not (path / f).is_file()]
    if missing:
        raise FileNotFoundError('Checkpoint download incomplete: ' + ', '.join(missing))

