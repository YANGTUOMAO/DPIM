"""No-checkpoint regression tests for the migration's intervention semantics."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from minicpm.backend import Backend, layer_hook
from minicpm.common import HOME, output_path, selected_layers
from minicpm.weights import scale_decoder_weights
from minicpm.s2h.pipeline import mean_difference, validate_states


def tiny_model():
    torch.manual_seed(7)
    return Qwen3ForCausalLM(Qwen3Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        vocab_size=80, attention_dropout=0.0, pad_token_id=0, eos_token_id=79,
    )).eval()


class CoreTests(unittest.TestCase):
    def test_extract_vectors_infer_and_configuration_rejection(self):
        from minicpm.s2h import pipeline as p
        with tempfile.TemporaryDirectory(dir=HOME) as folder:
            root = Path(folder)
            model = root / 'model'
            model.mkdir()
            (model / 'config.json').write_text(json.dumps(dict(
                model_type='minicpmo', version='4.5', num_hidden_layers=36, hidden_size=4096)))
            layers = root / 'layers.json'
            layers.write_text(json.dumps({'text': [0, 35]}))
            for kind, directory in p.FOLDERS.items():
                dest = root / 'data' / directory
                dest.mkdir(parents=True)
                for split, filename in [('train', 'train_100.json'), ('test', 'test_250.json')]:
                    (dest / filename).write_text(json.dumps([dict(
                        audio_file=split + '.wav', question=kind, scenario='test')]))
            args = SimpleNamespace(model=str(model), layers_config=layers, modality='text',
                                   data_root=root / 'data', run_dir=root / 'outputs',
                                   limit=1, output=None, beta=0.1, max_new_tokens=4,
                                   lasm_alpha=None, no_baseline=False)
            calls = []
            class FakeBackend:
                def __init__(self, path, modality, selected):
                    self.selected = selected
                def capture(self, row):
                    return torch.full((len(self.selected), 4096),
                                      1.0 if row['kind'] == 'safe' else 3.0)
                def generate(self, row, directions, beta, max_new_tokens):
                    calls.append(beta)
                    return 'test answer'
            with patch.object(p, 'Backend', FakeBackend):
                p.extract(args)
                vectors = p.load_vectors(args.run_dir / 'vectors.pt', p.model_settings(args))
                self.assertTrue(torch.equal(vectors['directions'], torch.full((2, 4096), 2.0)))
                p.infer(args)
                self.assertEqual(calls, [0, .1, 0, .1])
                p.infer(args)  # Successful rows resume without constructing the backend.
                self.assertEqual(len(calls), 4)
                layers.write_text(json.dumps({'text': [1, 35]}))
                with self.assertRaises(ValueError):
                    p.infer(args)

    def test_exact_seven_matrices_norms_biases_and_other_layers_unchanged(self):
        model = tiny_model()
        before = {k: p.clone() for k, p in model.named_parameters()}
        self.assertEqual(scale_decoder_weights(model.model.layers, [0], 1.1), 7)
        changed = []
        for k, p in model.named_parameters():
            if not torch.equal(before[k], p):
                changed.append(k)
                torch.testing.assert_close(p, before[k] * 1.1)
        self.assertEqual(len(changed), 7)
        self.assertTrue(all('layers.0.' in k and '_proj.weight' in k for k in changed))
        with self.assertRaises(RuntimeError):
            scale_decoder_weights(model.model.layers, [0], 1.1)

    def test_invalid_selection_is_atomic(self):
        model = tiny_model()
        original = model.model.layers[0].self_attn.q_proj.weight.clone()
        for layers, alpha in [([0, 9], 1.1), ([0, 0], 1.1), ([0], float('nan'))]:
            with self.assertRaises(ValueError):
                scale_decoder_weights(model.model.layers, layers, alpha)
            self.assertTrue(torch.equal(original, model.model.layers[0].self_attn.q_proj.weight))

    def test_noop_and_prefill_capture_agree(self):
        model = tiny_model()
        embeds = model.get_input_embeddings()(torch.tensor([[1, 2, 3]]))
        mask = torch.ones(1, 3, dtype=torch.long)
        b = Backend.__new__(Backend)
        b.model = SimpleNamespace(llm=model)
        b.layers, b.selected_layers = model.model.layers, [0, 1]
        b.embeddings = lambda row: (embeds, mask)
        capture = b.capture({})
        prefill = []
        with layer_hook(b.layers[1], capture=prefill):
            baseline = model.generate(inputs_embeds=embeds, attention_mask=mask,
                                      max_new_tokens=3, min_new_tokens=3, do_sample=False)
        torch.testing.assert_close(capture[1], prefill[0])
        self.assertEqual(len(prefill), 3)
        scale_decoder_weights(b.layers, [0, 1], 1.0)
        with layer_hook(b.layers[0], delta=torch.zeros(32)):
            noop = model.generate(inputs_embeds=embeds, attention_mask=mask,
                                  max_new_tokens=3, min_new_tokens=3, do_sample=False)
        self.assertTrue(torch.equal(baseline, noop))
        self.assertEqual(baseline.shape, (1, 3))  # No prompt tokens to slice away.

    def test_hook_changes_only_last_token_and_cleans_up(self):
        layer = torch.nn.Identity()
        for length in [5, 1]:  # prefill and cached decode
            x = torch.zeros(1, length, 32)
            with layer_hook(layer, delta=torch.ones(32)):
                out = layer(x)
                self.assertEqual(out[0, -1].sum().item(), 32)
                self.assertEqual(out[:, :-1].sum().item(), 0)
                self.assertEqual(x.sum().item(), 0)
            self.assertTrue(torch.equal(layer(x), x))
        with self.assertRaises(RuntimeError):
            with layer_hook(layer, delta=torch.ones(32)):
                raise RuntimeError('test')
        self.assertEqual(len(layer._forward_hooks), 0)

    def test_tuple_hook(self):
        class Block(torch.nn.Module):
            def forward(self, x):
                return x, 'cache'
        layer = Block()
        with layer_hook(layer, delta=torch.ones(32)):
            out, cache = layer(torch.zeros(1, 1, 32))
        self.assertEqual(cache, 'cache')
        self.assertEqual(out.sum().item(), 32)

    def test_direction_is_raw_harmful_minus_safe(self):
        safe = torch.ones(3, 2, 4096, dtype=torch.bfloat16)
        _, _, direction = mean_difference(safe, safe * 4)
        self.assertEqual(direction.dtype, torch.float32)
        self.assertTrue(torch.equal(direction, torch.full((2, 4096), 3.0)))
        with self.assertRaises(ValueError):
            validate_states(torch.zeros(2, 2048), {'layers': [0, 1], 'hidden_size': 4096})

    def test_layers_require_explicit_valid_selection(self):
        with tempfile.TemporaryDirectory(dir=HOME) as folder:
            p = Path(folder) / 'layers.json'
            for value in [None, [], [35, 0], [0, 0], [36], [True]]:
                p.write_text(json.dumps({'text': value}))
                with self.assertRaises(ValueError):
                    selected_layers(p, 'text')
            p.write_text(json.dumps({'text': [0, 35]}))
            self.assertEqual(selected_layers(p, 'text'), [0, 35])
        with self.assertRaises(ValueError):
            output_path(HOME.parent / 'outside.json')

    def test_generation_uses_new_tokens_and_explicit_greedy(self):
        b = Backend.__new__(Backend)
        class Tokenizer:
            unk_token_id = -1
            all_special_tokens = ['<|im_end|>', '<|tts_eos|>']
            def convert_tokens_to_ids(self, token):
                return 79
            def decode(self, ids, **kwargs):
                self.ids = ids.tolist()
                return 'answer<|im_end|>'
        tok = Tokenizer()
        def generate(**kwargs):
            self.assertFalse(kwargs['do_sample'])
            self.assertEqual(kwargs['num_beams'], 1)
            self.assertEqual(kwargs['repetition_penalty'], 1.0)
            self.assertFalse(kwargs['output_hidden_states'])
            return torch.tensor([[5, 79]])
        b.processor = SimpleNamespace(tokenizer=tok)
        b.model = SimpleNamespace(llm=SimpleNamespace(generate=generate),
                                  terminators=['<|im_end|>'],
                                  config=SimpleNamespace(max_position_embeddings=100))
        b.embeddings = lambda row: (torch.zeros(1, 20, 32), torch.ones(1, 20))
        self.assertEqual(b.generate({}, max_new_tokens=4), 'answer')
        self.assertEqual(tok.ids, [5, 79])


if __name__ == '__main__':
    unittest.main()
