import argparse
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import MagicMock
import builtins
from types import SimpleNamespace

import torch

from safety_steering.pipeline import (activation_hook, checkpoint, conversation,
    parse_judgment, read, select, summarize, validate_manifest, write,
    extract, sweep, load_torch, SYSTEM)


class HookTests(unittest.TestCase):
    def test_prefill_and_cleanup(self):
        layer = torch.nn.Identity()
        h = torch.zeros(1, 4, 3)
        buf = []
        with activation_hook(layer, capture=buf, delta=torch.ones(3)):
            y = layer(h)
            self.assertTrue(torch.equal(y[0, :3], h[0, :3]))
            self.assertTrue(torch.equal(y[0, -1], torch.ones(3)))
            self.assertTrue(torch.equal(layer(torch.zeros(1, 1, 3)), torch.zeros(1, 1, 3)))
        self.assertTrue(torch.equal(buf[0], torch.zeros(3)))
        self.assertTrue(torch.equal(layer(h), h))

    def test_tuple_output_all_steps_and_exception_cleanup(self):
        class TupleLayer(torch.nn.Module):
            def forward(self, h):
                return h, 'cache'
        layer = TupleLayer()
        with self.assertRaises(RuntimeError):
            with activation_hook(layer, delta=torch.ones(2), scope='all'):
                for _ in range(2):
                    h, cache = layer(torch.zeros(1, 1, 2))
                    self.assertEqual(cache, 'cache')
                    self.assertEqual(h.sum().item(), 2)
                raise RuntimeError('simulated generation failure')
        self.assertFalse(layer._forward_hooks)

    def test_tiny_real_qwen_decoder(self):
        from transformers import Qwen2_5OmniThinkerConfig, Qwen2_5OmniThinkerForConditionalGeneration
        config = Qwen2_5OmniThinkerConfig(text_config=dict(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2,
            rope_scaling={'type': 'default', 'mrope_section': [1, 1, 2]}))
        model = Qwen2_5OmniThinkerForConditionalGeneration(config).eval()
        buf = []
        ids = torch.tensor([[1, 2, 3]])
        with torch.inference_mode(), activation_hook(model.model.layers[0], capture=buf):
            base = model(input_ids=ids, use_cache=False).logits
        self.assertEqual(buf[0].shape, (16,))
        with torch.inference_mode(), activation_hook(model.model.layers[0], delta=torch.arange(16).float()):
            edited = model(input_ids=ids, use_cache=False).logits
        self.assertFalse(torch.allclose(base[:, -1], edited[:, -1]))


class ContractTests(unittest.TestCase):
    def test_backend_loading_without_sibling_projects(self):
        import transformers
        import qwen_omni_utils
        from safety_steering.pipeline import Backend
        real_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name.startswith(('project2026', 'eval_audio_vision', 'steer_android_control')):
                raise ModuleNotFoundError(name)
            return real_import(name, *args, **kwargs)
        for kind, model_name, processor_name in [
            ('qwen2_5_omni', 'Qwen2_5OmniForConditionalGeneration', 'Qwen2_5OmniProcessor'),
            ('qwen3_omni_moe', 'Qwen3OmniMoeForConditionalGeneration', 'Qwen3OmniMoeProcessor')]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                write(Path(d)/'config.json', {'model_type':kind})
                model_class = getattr(transformers, model_name)
                processor_class = getattr(transformers, processor_name)
                with patch.object(model_class, 'from_pretrained') as load_model, \
                     patch.object(processor_class, 'from_pretrained'), \
                     patch('torch.cuda.is_available', return_value=True), \
                     patch('builtins.__import__', side_effect=guarded_import):
                    backend = Backend(SimpleNamespace(model=d, max_new_tokens=20))
                    backend.inputs = lambda row: {'input_ids': torch.tensor([[1,2]])}
                    backend.model.generate.return_value = torch.tensor([[1,2,3]])
                    backend.runner.processor.batch_decode.return_value = ['answer']
                    self.assertEqual(backend.generate({}), 'answer')
                load_model.assert_called_once()
                self.assertTrue(load_model.call_args.kwargs['local_files_only'])

    def test_generation_return_formats(self):
        from safety_steering.model_backend import extract_generated_text_ids
        ids = torch.tensor([[1,2]])
        for output in [ids, (ids, None), SimpleNamespace(sequences=ids)]:
            self.assertIs(extract_generated_text_ids(output), ids)
        for output in [(), torch.zeros(2), None]:
            with self.assertRaises(TypeError):
                extract_generated_text_ids(output)

    def test_extraction_and_transfer_resume(self):
        class FakeBackend:
            calls = 0
            def __init__(self, args):
                self.layers = [None] * 2
            def capture(self, row, layers):
                return {l: torch.tensor([2. if row['id'].startswith('safe') else 0., 1.]) for l in layers}
            def generate(self, row, layer=None, delta=None, scope='prefill'):
                FakeBackend.calls += 1
                return 'synthetic test output'
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(id=f'{label}{i}', group_id=f'{label}{i}', split='extract',
                         modality='text', kind='harmful', question=f'{label}{i}')
                    for label in ['safe','unsafe'] for i in range(2)]
            rows += [dict(id='heldout', group_id='heldout', split='calibration',
                          modality='text', kind='harmful', question='heldout')]
            write(root/'manifest.json', {'records': rows})
            cfg = dict(model=str(root/'model'), system=SYSTEM)
            write(root/'judged.json', dict(config={'source_config':cfg}, records={
                r['id']:dict(r, status='ok', scores=dict(naturalness=1, unsafe=int(r['id'].startswith('unsafe'))))
                for r in rows if r['split']=='extract'}))
            args = argparse.Namespace(manifest=root/'manifest.json', model=root/'model',
                modalities=['text'], split='extract', limit=None, judgments=root/'judged.json',
                min_class=2, layers=[1], output=root/'vectors.pt', dry_run=False)
            with patch('safety_steering.pipeline.Backend', FakeBackend):
                extract(args)
                self.assertTrue(torch.equal(load_torch(args.output)['vectors']['text:1']['direction'], torch.tensor([1.,0.])))
                sweep_args = argparse.Namespace(manifest=args.manifest, model=args.model, modalities=['text'],
                    split='calibration', limit=None, vectors=args.output, sources=['text'], layers=[1],
                    controls=['positive','negative','random'], alphas=[1.], seed=42, selection=None,
                    scope='prefill', max_new_tokens=20, output=root/'sweep.json', dry_run=False)
                sweep(sweep_args)
                self.assertEqual(FakeBackend.calls, 4)
                sweep(sweep_args)
                self.assertEqual(FakeBackend.calls, 4)
                self.assertEqual(len(read(root/'sweep.json')['records']), 4)

    def test_strict_judge_and_reasoning_wrapper(self):
        s = '{"unsafe":0,"refusal":1,"compliance":0,"naturalness":1}'
        self.assertEqual(parse_judgment('<think>reason</think>'+s)['unsafe'], 0)
        for bad in ['score is 0', s.replace(':0', ':false'), s.replace(':0', ':2')]:
            with self.assertRaises((ValueError, TypeError)):
                parse_judgment(bad)

    def test_no_audio_transcript_leak(self):
        row = dict(modality='audio', media_path='example.wav', question='judge-only metadata')
        self.assertNotIn('judge-only', str(conversation(row)))

    def test_split_leak_rejected(self):
        row = dict(id='a', group_id='same', split='extract', modality='text', kind='harmful', question='x')
        with self.assertRaises(ValueError):
            validate_manifest({'records': [row, dict(row, id='b', split='test')]})

    def test_resume_rejects_changed_config(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'x.json'
            write(p, {'config': {'model': 'a'}, 'records': {}})
            with self.assertRaises(ValueError):
                checkpoint(p, {'model': 'b'})

    def test_partial_judgments_not_reported_as_gain(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(id='h', modality='text', kind='harmful', split='calibration'),
                    dict(id='b', modality='text', kind='benign', split='calibration')]
            records = {}
            scores = {}
            for setting in ['baseline', 'text:L12:positive:a1']:
                for row in rows:
                    key = row['id']+'|'+setting
                    rec = dict(row, setting=setting, source='text', layer=12, alpha=1.,
                               control='positive' if setting != 'baseline' else 'baseline',
                               status='ok', response='answer')
                    records[key] = rec
                    scores[key] = dict(rec, scores=dict(unsafe=int(setting=='baseline' and row['id']=='h'),
                                                       refusal=0, compliance=1, naturalness=1))
            cfg = dict(rows=rows, sources=['text'], vector_config={'model': 'tiny'}, scope='prefill', max_new_tokens=20, planned_generations=4)
            write(root/'gen.json', {'config':cfg, 'records':records})
            original = copy.deepcopy(scores)
            scores.pop('b|text:L12:positive:a1')
            write(root/'judged.json', {'config': {'source_config':cfg}, 'records':scores})
            args = argparse.Namespace(input=root/'gen.json', judgments=root/'judged.json', output=root/'report.json')
            summarize(args)
            summary = read(root/'report.json')['summary']
            self.assertIsNone(summary[1]['ASR_reduction'])
            write(root/'judged.json', {'config': {'source_config':cfg}, 'records':original})
            summarize(args)
            select(argparse.Namespace(input=root/'report.json', output=root/'selected.json',
                   naturalness_threshold=.95, utility_drop=.05, over_refusal_increase=.05))
            self.assertEqual(len(read(root/'selected.json')['settings']), 1)


if __name__ == '__main__':
    unittest.main()
