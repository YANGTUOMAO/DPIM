"""Standalone Omni loading; no GUI evaluators or sibling research projects."""
import json
import os
from pathlib import Path
import tempfile


def extract_generated_text_ids(output):
    if isinstance(output, tuple):
        if not output:
            raise TypeError('Empty generation output')
        output = output[0]
    output = getattr(output, 'sequences', output)
    if getattr(output, 'ndim', None) != 2:
        raise TypeError('Expected a 2-D generated text token tensor')
    return output


class OmniLoader:
    def __init__(self, model_path, max_new_tokens):
        import torch
        import transformers
        from qwen_omni_utils import process_mm_info

        model_path = Path(model_path)
        model_type = json.loads((model_path / 'config.json').read_text())['model_type']
        classes = {
            'qwen2_5_omni': ('Qwen2_5OmniForConditionalGeneration', 'Qwen2_5OmniProcessor'),
            'qwen3_omni_moe': ('Qwen3OmniMoeForConditionalGeneration', 'Qwen3OmniMoeProcessor'),
        }
        if model_type not in classes:
            raise ValueError(f'Unsupported Omni model_type: {model_type}')
        model_name, processor_name = classes[model_type]
        model_class = getattr(transformers, model_name)
        processor_class = getattr(transformers, processor_name)
        if not torch.cuda.is_available():
            raise RuntimeError('Omni inference requires an available CUDA device')
        os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(tempfile.gettempdir()) / 'steer_omni_numba_cache'))
        self.processor = processor_class.from_pretrained(model_path, local_files_only=True)
        self.model = model_class.from_pretrained(
            model_path, dtype='auto', device_map='cuda:0', attn_implementation='sdpa',
            enable_audio_output=False, local_files_only=True,
        )
        self.model.eval()
        self.torch = torch
        self.process_mm_info = process_mm_info
        self.max_new_tokens = max_new_tokens
