import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import trimodal
from types import SimpleNamespace
import torch
from torch import nn
from defense import Defense_RefusalSteering
from trimodal import inputs, selected


class OriginalAlgorithmTests(unittest.TestCase):
    def make_defense(self):
        language = SimpleNamespace(layers=nn.ModuleList([nn.Identity(), nn.Identity()]))
        model = SimpleNamespace(language_model=language, layer_num=2, device='cpu')
        return Defense_RefusalSteering(model, 'qwen2_5Omni', alpha=.1, k_=1, lambda_=1)

    def test_original_svd_and_lambda_zero(self):
        defense = self.make_defense()
        safe = torch.tensor([[-2., 0., 0.], [0., 0., 0.], [2., 0., 0.]])
        direction = torch.tensor([3., 4., 0.])
        for layer in range(2):
            defense.safe_hiddens[layer] = list(safe)
            defense.safe_refusal_hiddens[layer] = list(safe + 1)
            defense.harm_hiddens[layer] = list(safe + 2)
            defense.harm_refusal_hiddens[layer] = list(safe + 2 + direction)
        defense.compute_steering_vector()
        full = defense.steering_vector.copy()
        torch.testing.assert_close(full[0], torch.tensor([0., 4., 0.]))
        defense.lambda_ = 0
        defense.compute_steering_vector()
        torch.testing.assert_close(defense.steering_vector[0], direction)
        torch.testing.assert_close(full[0], torch.tensor([0., 4., 0.]))

    def test_all_layers_last_token_prefill_and_decode(self):
        defense = self.make_defense()
        defense.steering_vector = {i: torch.tensor([1., 2., 3.]) for i in range(2)}
        defense.hook_vector()
        for length in [4, 1]:
            for layer in defense.language_model.layers:
                defense.do_steering = False
                torch.testing.assert_close(layer(torch.zeros(1, length, 3)), torch.zeros(1, length, 3))
                defense.do_steering = True
                value = layer(torch.zeros(1, length, 3))
                torch.testing.assert_close(value[0, -1], torch.tensor([.1, .2, .3]))
                self.assertEqual(value[:, :-1].count_nonzero().item(), 0)

    def test_no_question_leak_to_media_prompt(self):
        row = dict(question='UNIQUE QUESTION', audio_path='a.wav', image_path='i.png')
        self.assertEqual(inputs(row, 'text')['input_text'], row['question'])
        for modality in ['audio', 'vision']:
            self.assertEqual(inputs(row, modality)['input_text'], '')

    def test_split_selection(self):
        data = [dict(split='train', kind='harmful'), dict(split='test', kind='benign')]
        self.assertEqual(selected(data, 'train', 'harmful', 1), data[:1])
        with self.assertRaises(ValueError):
            selected(data, 'train', 'harmful', 2)


class RunnerTests(unittest.TestCase):
    def test_generation_conditions_resume_and_config_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trimodal.save(root / 'config.json', {})
            trimodal.save(root / 'manifest.json', {'records': []})
            rows = [dict(id=f'{split}/{kind}/{i}', split=split, kind=kind,
                         question=f'{kind} {i}', scenario='test', audio_path='a.wav', image_path='i.png')
                    for split in ['train', 'test'] for kind in ['harmful', 'benign'] for i in range(3)]
            args = SimpleNamespace(output=root, run='test', model=str(root), source='audio',
                                   num_train=3, limit=1, alpha=.1, lambda_=1., k=1, exp=0,
                                   seed=42, modalities=['text', 'audio', 'vision'])
            calls = []
            language = SimpleNamespace(layers=nn.ModuleList([nn.Identity()]))
            def respond(**kwargs):
                calls.append(kwargs)
                value = language.layers[0](torch.zeros(1, 2, 3))[0, -1].tolist()
                return str(value)
            model = SimpleNamespace(language_model=language, layer_num=1, device='cpu', generate_response=respond)
            def accumulate(defense, input_text, audio_path, data_type):
                n = len(defense.safe_hiddens[0] if data_type == 'safe' else defense.harm_hiddens[0])
                base = torch.tensor([float(n), 0., 0.])
                getattr(defense, data_type + '_hiddens')[0].append(base)
                getattr(defense, data_type + '_refusal_hiddens')[0].append(base + torch.tensor([3., 4., 0.]))
            with patch('trimodal.records', return_value=rows), patch('trimodal.backend', return_value=model), \
                 patch('torch.cuda.is_available', return_value=True), \
                 patch.object(Defense_RefusalSteering, 'accumulate_hiddens', accumulate):
                trimodal.generate(args)
                self.assertEqual(len(calls), 6)
                self.assertFalse((root / 'test/text/harmful/baseline/output-response.json').exists())
                self.assertFalse((root / 'test/text/harmful/refusal/output-response.json').exists())
                # Simulate a run written by the previous runner, then resume in place.
                old_cfg = trimodal.read(root / 'test/config.json')
                old_cfg['runner_sha256'] = 'old-runner'
                trimodal.save(root / 'test/config.json', old_cfg)
                with patch.object(Defense_RefusalSteering, 'accumulate_hiddens', side_effect=AssertionError('must reuse activations')):
                    trimodal.generate(args)
                self.assertEqual(len(calls), 6)
                args.all_conditions = True
                trimodal.generate(args)
                self.assertEqual(len(calls), 18)
                args.all_conditions = False
                def response(condition):
                    return trimodal.read(root / 'test/text/harmful' / condition / 'output-response.json')[0]['response']
                self.assertNotEqual(response('baseline'), response('refusal'))
                self.assertNotEqual(response('refusal'), response('sarsteer'))
                trimodal.generate(args)
                self.assertEqual(len(calls), 18)
                incompatible = dict(trimodal.read(root / 'test/config.json'))
                incompatible.pop('prompt_protocol')
                self.assertFalse(trimodal.compatible_run_config(incompatible, trimodal.config(args, rows)))
                args.alpha = .2
                with self.assertRaisesRegex(ValueError, 'configuration changed'):
                    trimodal.generate(args)


if __name__ == '__main__':
    unittest.main()
