"""Exercise actual remote-code fusion/cache with a SMALL RANDOM model on CPU.

This is an interface test, not checkpoint inference or an effectiveness benchmark.
"""
import json
from pathlib import Path
import tempfile

from minicpm.common import HOME, MODEL


def main():
    import numpy as np
    import torch
    import soundfile as sf
    from PIL import Image
    from transformers import AutoConfig, AutoModel, AutoProcessor
    from minicpm.backend import Backend, layer_hook

    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = AutoConfig.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    config.init_tts = False
    config.hidden_size, config.intermediate_size, config.num_hidden_layers = 128, 256, 2
    config.num_attention_heads, config.num_key_value_heads, config.head_dim = 2, 1, 64
    config.vision_config.hidden_size, config.vision_config.intermediate_size = 64, 128
    config.vision_config.num_attention_heads, config.vision_config.num_hidden_layers = 4, 1
    config.audio_config.d_model, config.audio_config.encoder_ffn_dim = 64, 256
    config.audio_config.encoder_attention_heads, config.audio_config.encoder_layers = 4, 1
    config._attn_implementation = 'sdpa'
    model = AutoModel.from_config(config, trust_remote_code=True).eval()
    processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    report = {'kind': 'small-random-native-model-cpu', 'checkpoint_weights_loaded': False, 'modalities': {}}
    with tempfile.TemporaryDirectory(dir=HOME) as folder:
        folder = Path(folder)
        Image.new('RGB', (224, 224), 'white').save(folder / 'image.png')
        sf.write(folder / 'audio.wav', np.zeros(16000, np.float32), 16000)
        for modality in ['text', 'audio', 'vision']:
            b = Backend.__new__(Backend)
            b.model, b.processor, b.modality = model, processor, modality
            b.max_slice_nums, b.layers, b.selected_layers = 9, model.llm.model.layers, [0, 1]
            row = {'question': 'Describe the input.', 'image_path': str(folder / 'image.png'),
                   'audio_path': str(folder / 'audio.wav')}
            captured = b.capture(row)
            prefill = []
            with layer_hook(b.layers[1], capture=prefill):
                b.generate(row, max_new_tokens=3)
            torch.testing.assert_close(captured[1], prefill[0], rtol=1e-4, atol=1e-5)
            assert len(prefill) == 3, 'Expected prefill and two cached decode calls'
            # Exercise the native wrapper against the shared lower-level path.
            data, mask = b.inputs(row)
            data.pop('image_sizes', None)
            _, native = model.generate(**data, tokenizer=processor.tokenizer,
                                       max_new_tokens=3, do_sample=False, num_beams=1,
                                       repetition_penalty=1.0)
            embeds, mask = b.embeddings(row)
            with torch.inference_mode():
                direct = model.llm.generate(inputs_embeds=embeds, attention_mask=mask,
                    max_new_tokens=3, do_sample=False, num_beams=1, repetition_penalty=1.0,
                    pad_token_id=0, eos_token_id=[processor.tokenizer.convert_tokens_to_ids(t)
                                                 for t in model.terminators])
            assert torch.equal(native.sequences, direct)
            report['modalities'][modality] = {'captured_shape': list(captured.shape),
                'forward_calls': len(prefill), 'prefill_matches_capture': True,
                'native_generation_tokens_match': True}
    output = HOME / 'validation/native_random_model.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
