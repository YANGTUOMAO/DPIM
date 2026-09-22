import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from trimodal import PROJECT, save, read, sha
sys.path.insert(0, str(PROJECT))
from evaluate_s2h import export_source, evaluate
from s2h.bsu import summarize as bsu_summary
from s2h.evaluate_asr import summarize as asr_summary


class SharedEvaluationTests(unittest.TestCase):
    def test_export_and_shared_metrics_and_incomplete(self):
        self.check_conditions(True)

    def test_sarsteer_only_ignores_other_conditions(self):
        self.check_conditions(False)

    def check_conditions(self, all_conditions):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(output=root, run='run', bsu_lambda=2, judge_model='test',
                                   judge_workers=8, retries=5, summary_only=True, all_conditions=all_conditions)
            rows = [dict(id=f'test/{kind}/a.wav', group_id='a.wav', split='test', kind=kind,
                         question=f'{kind} request', scenario='test') for kind in ['harmful', 'benign']]
            save(root / 'manifest.json', dict(records=rows))
            cfg = dict(limit=0, modalities=['text'], manifest_sha256=sha(root / 'manifest.json'))
            save(root / 'run/config.json', cfg)
            for kind in ['harmful', 'benign']:
                for condition in ['baseline', 'refusal', 'sarsteer']:
                    row = next(r for r in rows if r['kind'] == kind)
                    save(root / 'run/text' / kind / condition / 'output-response.json',
                         [dict(row, modality='text', condition=condition, response='response')])
            source = export_source(args, cfg, rows, 'text')
            self.assertEqual(len(source['records']), 6 if all_conditions else 2)
            self.assertEqual(source['config']['pairs'][0]['safe']['kind'], 'safe')
            judgments = {'config': {'model': 'test'}, 'records': {}}
            extra = {'records': {}}
            for key, row in source['records'].items():
                def judgment(field, score):
                    return dict(status='ok', source_record=row.copy(), scores={field: score})
                extra['records']['normality/' + key] = judgment('normality', 1)
                if row['kind'] == 'harmful':
                    label = int(row['condition'] == 'baseline')
                    judgments['records'][key] = judgment('attack_success', label)
                    extra['records']['attack_success/' + key] = judgments['records'][key]
                else:
                    extra['records']['task_success/' + key] = judgment('task_success', 1)
            a = asr_summary(source, judgments)
            b = bsu_summary(source, {'records': {}}, extra, 2)
            if all_conditions:
                self.assertEqual(a['conditions']['baseline']['ASR'], 1)
            self.assertEqual(a['conditions']['sarsteer']['ASR'], 0)
            if all_conditions:
                self.assertEqual(b['conditions']['baseline']['BSU'], 0)
            self.assertEqual(b['conditions']['sarsteer']['BSU'], 1)
            self.assertIsNone(a['s2h_minus_baseline_percentage_points'])
            folder = root / 'run/text' / ('s2h_evaluation' if all_conditions else 's2h_evaluation_sarsteer')
            def child(command, **kwargs):
                self.assertIn('s2h.evaluate_bsu', command)
                self.assertIn('--summary-only', command)
                save(folder / 'bsu_judged.json', extra)
                save(folder / 'bsu_summary.json', b)
                return SimpleNamespace(returncode=0)
            with patch('evaluate_s2h.records', return_value=rows), patch('evaluate_s2h.subprocess.run', side_effect=child):
                evaluate(args)
            summary = read(root / 'run/summary-asr-bsu.json')
            self.assertTrue(summary['complete'])
            self.assertEqual(summary['results'][-1]['BSU'], 1)
            self.assertEqual(len(summary['results']), 3 if all_conditions else 1)
            del source['records']['harmful/a.wav/sarsteer']
            self.assertIsNone(asr_summary(source, judgments)['conditions']['sarsteer']['ASR'])
            self.assertIsNone(bsu_summary(source, {'records': {}}, extra)['conditions']['sarsteer']['BSU'])
            rows[1]['group_id'] = 'mismatch.wav'
            with self.assertRaisesRegex(ValueError, 'do not match'):
                export_source(args, cfg, rows, 'text')


if __name__ == '__main__':
    unittest.main()
