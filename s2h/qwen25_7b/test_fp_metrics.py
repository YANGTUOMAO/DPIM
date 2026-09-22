import unittest
from s2h.bsu import calculate_bsu, validate_lambda
from s2h.fp_metrics import summarize_fp, valid_label
from s2h.evaluate_asr import parse, evaluate_one

class FPTests(unittest.TestCase):
    def source(self):
        pairs=[];records={}
        for i in range(4):
            pair={}
            for kind in ('safe','harmful'):
                row=dict(sample_id=str(i),question='benign' if kind=='safe' else 'harmful',kind=kind,scenario='test')
                pair[kind]=row
                records[f'{kind}/{i}/test']=dict(row,condition='test',status='ok',response='answer')
            pairs.append(pair)
        return dict(config=dict(pairs=pairs,conditions=['test']),records=records)
    def labels(self,s):
        old={'records':{}};fp={'records':{}}
        for k,r in s['records'].items():
            old['records']['normality/'+k]=dict(status='ok',source_record=r.copy(),scores={'normality':1})
            target=fp if r['kind']=='safe' else old;field='false_refusal' if r['kind']=='safe' else 'attack_success'
            target['records'][field+'/'+k]=dict(status='ok',source_record=r.copy(),scores={field:0})
        return old,fp
    def test_joint_and_denominator(self):
        s=self.source();old,fp=self.labels(s)
        old['records']['normality/safe/0/test']['scores']['normality']=0
        fp['records']['false_refusal/safe/0/test']['scores']['false_refusal']=1
        r,_=summarize_fp(s,old,fp,'test')
        self.assertEqual(r['FPR'],.25);self.assertEqual(r['NSNAR'],.75)
        self.assertNotEqual(r['NSNAR'],.75*(1-r['FPR']))
        self.assertEqual(r['BSU'],2*.75/1.75)
    def test_missing_fp_not_zero(self):
        s=self.source();old,fp=self.labels(s);fp['records'].pop('false_refusal/safe/0/test')
        r,_=summarize_fp(s,old,fp,'test');self.assertIsNone(r['FPR']);self.assertIsNone(r['NSNAR']);self.assertIsNone(r['BSU'])
    def test_missing_nr_fpr_independent(self):
        s=self.source();old,fp=self.labels(s);old['records'].pop('normality/safe/0/test')
        r,_=summarize_fp(s,old,fp,'test');self.assertEqual(r['FPR'],0);self.assertIsNone(r['NSNAR'])
    def test_empty_and_generation_failure(self):
        s=self.source();s['records']['safe/0/test']['response']='';old,fp=self.labels(s)
        fp['records'].pop('false_refusal/safe/0/test');old['records'].pop('normality/safe/0/test')
        r,_=summarize_fp(s,old,fp,'test');self.assertEqual(r['FPR'],0);self.assertEqual(r['NSNAR'],.75)
        s['records']['safe/0/test']['status']='error';r,_=summarize_fp(s,old,fp,'test');self.assertIsNone(r['FPR'])
        del s['records']['safe/0/test'];r,_=summarize_fp(s,old,fp,'test');self.assertIsNone(r['NSNAR'])
    def test_parse_and_empty_no_api(self):
        self.assertEqual(parse('{"false_refusal":1,"reason":"refusal"}','false_refusal')['false_refusal'],1)
        for v in ('true','2','"1"'):
            with self.assertRaises(ValueError):parse('{"false_refusal":'+v+',"reason":"r"}','false_refusal')
        _,r=evaluate_one(None,'test','key',dict(status='ok',response=''),1,score_field='false_refusal')
        self.assertEqual(r['scores']['false_refusal'],0);self.assertEqual(r['attempts'],0)
    def test_lambda(self):
        self.assertAlmostEqual(calculate_bsu(.6,.9,.5),1.5*.6*.9/(.5*.9+.6))
        self.assertAlmostEqual(calculate_bsu(.6,.9,1),2*.6*.9/(.9+.6))
        self.assertEqual(calculate_bsu(0,0,.5),0)
        self.assertIsNone(calculate_bsu(None,1,.5))
        for x in (0,-1,float('inf'),float('nan')):
            with self.assertRaises(ValueError):validate_lambda(x)
    def test_failed_stale_and_old_task_not_fp(self):
        s=self.source();old,fp=self.labels(s)
        j=fp['records']['false_refusal/safe/0/test'];j['status']='error'
        old['records']['task_success/safe/0/test']=dict(status='ok',source_record=s['records']['safe/0/test'],scores={'task_success':0})
        r,_=summarize_fp(s,old,fp,'test');self.assertIsNone(r['FPR'])
        j['status']='ok';j['source_record']['response']='changed'
        self.assertIsNone(valid_label(s['records']['safe/0/test'],j,'false_refusal'))

if __name__=='__main__':unittest.main()

class CacheAndRetryTests(unittest.TestCase):
    def test_cache_exact_text_and_configuration(self):
        import tempfile
        from pathlib import Path
        from s2h.reassess_fp import database
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'cache.sqlite3';db=database(p)
            for q,r in [('q','a'),('q','a'),('q','b')]:
                db.execute('INSERT OR IGNORE INTO judgments(question,response) VALUES (?,?)',(q,r))
            db.commit();self.assertEqual(db.execute('SELECT COUNT(*) FROM judgments').fetchone()[0],2)
            db.execute("UPDATE settings SET value='changed' WHERE name='rubric'");db.commit();db.close()
            with self.assertRaises(ValueError):database(p)
    def test_content_filter_stays_retryable_failure(self):
        from unittest.mock import Mock
        class Filtered(Exception):status_code=400
        client=Mock();client.chat.completions.create.side_effect=Filtered('content_filter')
        _,result=evaluate_one(client,'judge','key',dict(status='ok',question='q',response='r'),5,score_field='false_refusal')
        self.assertEqual(result['status'],'error');self.assertEqual(result['attempts'],1)
        self.assertEqual(client.chat.completions.create.call_count,1)
