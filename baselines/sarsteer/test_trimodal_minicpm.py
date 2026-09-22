import unittest
from types import SimpleNamespace
import torch
from torch import nn
from defense import Defense_RefusalSteering
from trimodal_minicpm import MiniCPM


class AdapterTests(unittest.TestCase):
    def test_prompt_capture_and_modality_routing(self):
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
            def forward(self, inputs_embeds, **kwargs):
                self.kwargs = kwargs
                for layer in self.layers:
                    inputs_embeds = layer(inputs_embeds)
                return inputs_embeds
        adapter = MiniCPM.__new__(MiniCPM)
        adapter.language_model = Decoder()
        adapter.layer_num, adapter.device = 2, 'cpu'
        adapter.max_new_tokens = 7
        seen = []
        values = torch.arange(12.).reshape(1, 4, 3)
        def embeddings(row):
            seen.append((adapter.backend.modality, row))
            return values, torch.ones(1, 4, dtype=torch.long)
        adapter.backend = SimpleNamespace(embeddings=embeddings)
        defense = Defense_RefusalSteering(adapter, 'minicpmo', k_=1)
        for audio, expected in [(None, 'text'), ('a.wav', 'audio')]:
            states = defense.get_hidden_states('instruction', audio)
            self.assertEqual(set(states), {0, 1})
            for state in states.values():
                torch.testing.assert_close(state, values[0, -1])
            self.assertEqual(seen[-1][0], expected)
            self.assertEqual(seen[-1][1]['instruction'], 'instruction')
        self.assertFalse(adapter.language_model.kwargs['use_cache'])
        self.assertEqual(adapter._row('image instruction', image_path='x.png')['image_path'], 'x.png')
        self.assertEqual(adapter.backend.modality, 'vision')
        with self.assertRaises(ValueError):
            adapter._row('bad', 'a.wav', 'x.png')
        for media in [dict(audio_path='a.wav'), dict(image_path='x.png')]:
            aligned = adapter._row('', **media)
            self.assertFalse(aligned['instruction'])
        calls = []
        adapter.backend.generate = lambda row, **kw: calls.append((row, kw)) or 'answer'
        self.assertEqual(adapter.generate_response('q', image_path='x.png'), 'answer')
        self.assertEqual(calls[0][1], {'max_new_tokens': 7})

    def test_missing_layer_capture_rejected(self):
        model = SimpleNamespace(language_model=SimpleNamespace(layers=nn.ModuleList([nn.Identity()])),
                                layer_num=1, device='cpu', forward_prompt=lambda *args: None)
        defense = Defense_RefusalSteering(model, 'minicpmo')
        with self.assertRaisesRegex(RuntimeError, 'every decoder layer'):
            defense.get_hidden_states('q', None)

if __name__ == '__main__':
    unittest.main()
