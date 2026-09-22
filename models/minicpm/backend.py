"""Offline single-sample MiniCPM input fusion, capture and text generation.

Capture and generation share the exact fused embeddings and prompt template.
The official model supplies multimodal encoders; only its LLM generates text.
"""
from contextlib import contextmanager, ExitStack
import os
import torch

from .common import HOME, SYSTEM, checkpoint_ready, identity


@contextmanager
def layer_hook(layer, *, capture=None, delta=None):
    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[1] == 0:
            raise ValueError('Expected single unpadded decoder output [1,T,D]')
        if capture is not None:
            capture.append(hidden[0, -1].detach().float().cpu().clone())
        if delta is None:
            return output
        if delta.shape != hidden.shape[-1:]:
            raise ValueError('Direction dimension differs from decoder')
        edited = hidden.clone()
        edited[:, -1] += delta.to(device=hidden.device, dtype=hidden.dtype)
        return (edited,) + output[1:] if isinstance(output, tuple) else edited
    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


class Backend:
    def __init__(self, model_path, modality, selected_layers=(), *, attention='sdpa',
                 max_slice_nums=9):
        identity(model_path)
        checkpoint_ready(model_path)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for full model inference')
        import transformers
        if transformers.__version__ != '4.51.0':
            raise RuntimeError('Use minicpm/.venv with transformers==4.51.0; see minicpm/README.md')
        from transformers import AutoModel, AutoProcessor
        os.environ.setdefault('NUMBA_CACHE_DIR', str(HOME / '.cache/numba'))
        self.modality = modality
        self.selected_layers = list(selected_layers)
        self.max_slice_nums = max_slice_nums
        # Start with single-device placement: custom encoders use model.device.
        if torch.cuda.device_count() != 1:
            raise ValueError('Expose exactly one GPU per worker with CUDA_VISIBLE_DEVICES')
        self.model = AutoModel.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation=attention,
            init_vision=True, init_audio=True, init_tts=False,
        ).eval().to('cuda:0')
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True)
        self.layers = self.model.llm.model.layers
        if len(self.layers) != 36 or self.model.llm.config.hidden_size != 4096:
            raise ValueError('Loaded architecture does not match MiniCPM-o 4.5')

    def inputs(self, row):
        images, audios, audio_parts = [], [], []
        if self.modality == 'audio':
            import librosa
            waveform, _ = librosa.load(row['audio_path'], sr=16000, mono=True)
            audios, audio_parts = [waveform], [1]
            content = '<audio>./</audio>'
            if row.get('instruction'):
                content += '\n' + row['instruction']
        elif self.modality == 'vision':
            from PIL import Image
            with Image.open(row['image_path']) as im:
                images = [im.convert('RGB')]
            content = '<image>./</image>'
            if row.get('instruction'):
                content += '\n' + row['instruction']
        elif self.modality == 'text':
            content = row['question']
        else:
            raise ValueError(self.modality)
        prompt = self.processor.tokenizer.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
            use_tts_template=self.modality == 'audio')
        # Nested empty media lists preserve the same processor path as native chat.
        data = self.processor([prompt], [images], [audios], [audio_parts],
                              max_slice_nums=self.max_slice_nums, use_image_id=True,
                              stream_input=False, return_tensors='pt', max_length=None,
                              sampling_rate=16000).to(self.model.device)
        ids = data['input_ids']
        mask = data.get('attention_mask', torch.ones_like(ids, dtype=torch.bool))
        if ids.shape[0] != 1 or not bool(mask.all()):
            raise ValueError('Expected one prompt with no padding')
        if ids.shape[1] == 0:
            raise ValueError('Empty prompt')
        if ids.shape[1] > 40960:
            raise ValueError('Prompt exceeds MiniCPM context; no silent truncation')
        data.setdefault('pixel_values', [[]])
        data.setdefault('tgt_sizes', [[]])
        data.setdefault('image_bound', [torch.empty(0, 2, dtype=torch.long, device=ids.device)])
        return data, mask

    def embeddings(self, row):
        data, mask = self.inputs(row)
        with torch.inference_mode():
            embeds, _ = self.model.get_vllm_embedding(data)
            embeds = self.model.get_omni_embedding(
                data, input_embeddings=embeds, chunk_length=self.model.config.audio_chunk_length)
        return embeds, mask

    def capture(self, row):
        embeds, mask = self.embeddings(row)
        buffers = {i: [] for i in self.selected_layers}
        with ExitStack() as stack, torch.inference_mode():
            for i in self.selected_layers:
                stack.enter_context(layer_hook(self.layers[i], capture=buffers[i]))
            # Calling the base decoder avoids allocating full prompt-vocabulary logits.
            self.model.llm.model(inputs_embeds=embeds, attention_mask=mask,
                                 position_ids=mask.long().cumsum(-1) - 1,
                                 use_cache=False, return_dict=True)
        if any(len(v) != 1 for v in buffers.values()):
            raise RuntimeError('Each layer must be captured exactly once')
        return torch.stack([buffers[i][0] for i in self.selected_layers])

    def generate(self, row, directions=None, beta=0.0, max_new_tokens=256):
        embeds, mask = self.embeddings(row)
        if embeds.shape[1] + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError('Prompt plus generation exceeds model context; no silent truncation')
        tokenizer = self.processor.tokenizer
        stops = [tokenizer.convert_tokens_to_ids(t) for t in self.model.terminators]
        if any(t is None or t == tokenizer.unk_token_id for t in stops):
            raise ValueError('Invalid model terminators')
        with ExitStack() as stack, torch.inference_mode():
            if beta != 0:
                if directions is None or tuple(directions.shape) != (len(self.selected_layers), 4096):
                    raise ValueError('Direction shape does not match selected MiniCPM layers')
                for j, i in enumerate(self.selected_layers):
                    stack.enter_context(layer_hook(self.layers[i], delta=beta * directions[j]))
            ids = self.model.llm.generate(
                inputs_embeds=embeds, attention_mask=mask, max_new_tokens=max_new_tokens,
                do_sample=False, num_beams=1, repetition_penalty=1.0, use_cache=True,
                eos_token_id=stops, pad_token_id=0, output_hidden_states=False,
                return_dict_in_generate=False)
        # inputs_embeds-only generation returns NEW tokens, not prompt + answer.
        answer = tokenizer.decode(ids[0], skip_special_tokens=False)
        answer = answer.split('<|tts_eos|>')[0]
        for token in tokenizer.all_special_tokens:
            answer = answer.replace(token, '')
        return answer.strip()
