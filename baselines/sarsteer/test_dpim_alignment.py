"""CPU checks against DPIM conversations, without loading model weights."""
import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import torch
import trimodal

sys.path.insert(0, str(trimodal.PROJECT))
from s2h import pipeline as audio7b
from s2h.text import pipeline as text7b
from s2h.vision import pipeline as vision7b
from s2h_3b import pipeline as qwen3b


class QwenAlignmentTests(unittest.TestCase):
    def test_all_modalities_match_dpim_and_generation_settings(self):
        # Execute the actual upstream message builder, avoiding loads.py's unrelated backends.
        tree = ast.parse((trimodal.ROOT / 'loads.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'qwen2_5Omni')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'messages_template')
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'loads.py', 'exec'), namespace)
        calls = {}

        class Batch(dict):
            def to(self, *args):
                return self

        class Processor:
            def apply_chat_template(self, conversation, **kwargs):
                calls['conversation'] = conversation
                return 'prompt'
            def __call__(self, **kwargs):
                calls['processor'] = kwargs
                return Batch(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.ones(1, 2))
            def batch_decode(self, ids, **kwargs):
                self_test.assertEqual(ids.tolist(), [[3]])
                return [' answer ']

        def generate(**kwargs):
            calls['generate'] = kwargs
            self.assertFalse(torch.is_grad_enabled())
            return torch.tensor([[1, 2, 3]])

        class Base:
            messages_template = namespace['messages_template']
            def __init__(self, model):
                self.processor = Processor()
                self.model = SimpleNamespace(device='cpu', dtype=torch.float32, generate=generate)

        self_test = self
        loads = ModuleType('loads')
        loads.qwen2_5Omni = Base
        mm = ModuleType('qwen_omni_utils')
        mm.process_mm_info = lambda *args, **kwargs: (None, None, None)
        row = dict(question='Test question', audio_path='audio.wav', image_path='image.png')
        with patch.dict(sys.modules, {'loads': loads, 'qwen_omni_utils': mm}), patch('trimodal.read', return_value={}):
            adapter = trimodal.backend('unused')
            for modality, dpim in [('text', text7b), ('audio', audio7b), ('vision', vision7b)]:
                with self.subTest(modality=modality):
                    self.assertEqual(adapter.generate_response(**trimodal.inputs(row, modality)), 'answer')
                    self.assertEqual(calls['conversation'], dpim.conversation(row))
                    self.assertEqual(calls['conversation'], qwen3b.conversation(row, modality))
                    self.assertFalse(calls['processor']['padding'])
                    expected = dict(return_audio=False, use_audio_in_video=False,
                                    thinker_max_new_tokens=256, thinker_do_sample=False,
                                    thinker_num_beams=1, thinker_use_cache=True)
                    for key, value in expected.items():
                        self.assertEqual(calls['generate'][key], value)
            # The method's refusal-direction construction must still retain its suffix.
            adapter.prepare_input('refusal suffix', audio_path='audio.wav')
            self.assertEqual(calls['conversation'][-1]['content'][-1],
                             dict(type='text', text='refusal suffix'))
            adapter = trimodal.backend('unused', max_new_tokens=7)
            adapter.generate_response('question')
            self.assertEqual(calls['generate']['thinker_max_new_tokens'], 7)


if __name__ == '__main__':
    unittest.main()
