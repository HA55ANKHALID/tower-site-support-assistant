"""Credential-free tests; no live Gemini calls or acceptance grades."""
import unittest
from pathlib import Path
from retrieval import BM25, rrf, split_roaming, allowed_roaming
from tower_agent import TowerData
from evaluate import metrics
class LocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.data=TowerData()
    def test_source_inventory(self):
        d=self.data
        self.assertEqual((len(d.rows),len(d.sites),len(d.incidents),len(d.artifacts)),(27,24,84,9))
        self.assertEqual(len({r['chunk_id'] for r in d.rows}),27)
        self.assertTrue(all(r['source'].startswith('knowledge_base/') for r in d.rows))
    def test_exact_incident_match(self):
        hits=self.data.history('LHR-045','A-17')['matches']
        self.assertEqual([r['incident_id'] for r in hits],['INC-0001','INC-0002'])
        self.assertTrue(all(r['status']=='Closed' for r in hits))
        self.assertEqual([r['incident_id'] for r in self.data.history('KHI-012','P-04')['matches']],['INC-0005'])
    def test_no_matching_incident(self):
        r=self.data.history('ISB-019','A-17')
        self.assertFalse(r['matches']); self.assertIn('A-18',r['other_recorded_codes'])
        self.assertIn('INC-0006',[x['incident_id'] for x in r['other_incident_identifiers']])
    def test_model_mismatch(self):
        self.assertEqual(self.data.site('LHR-045')['equipment_model'],'NS-200')
        self.assertEqual(self.data.artifacts['PANEL-006']['equipment_model'],'NS-220')
    def test_allowlist(self):
        self.assertEqual(self.data.find_artifacts('NS-220','reference_diagram')[0]['artifact_id'],'DIAG-002')
        for aid in self.data.artifacts: self.assertTrue(self.data.path(aid).is_file())
        with self.assertRaises(ValueError): self.data.path('../../etc/passwd')
        with self.assertRaises(ValueError): self.data.history('INVALID','A-17')
        with self.assertRaises(ValueError): self.data.history('LHR-045','A-17 OR 1=1')
    def test_bm25_and_fusion(self):
        r=[{'chunk_id':'a','text':'RB-7D-1GB roaming tariff'},{'chunk_id':'b','text':'LB-7D-1GB local tariff'}]
        bm=BM25(r); self.assertEqual(bm.search('RB-7D-1GB',1)[0]['chunk_id'],'a')
        self.assertEqual(bm.search('RB-7D-1GB',1,{'b'}),[])
        self.assertEqual(rrf([[r[0],r[1]],[r[0]]])[0]['chunk_id'],'a')
    def test_fixed_k_metrics(self):
        rows=[{'section_id':'EM-02'},{'section_id':'EM-02'},{'section_id':'TG-02'}]
        m=metrics(rows,{'EM-02','TG-02'},5)
        self.assertEqual((m['precision_at_k'],m['recall_at_k'],m['mrr']),(.4,1,1))
    def test_roaming_metadata(self):
        data=Path(__file__).resolve().parent.parent/'data'
        rows=split_roaming(data, sorted(p.name for p in data.glob('*.txt')))
        ids=allowed_roaming(rows,{'scope':'roaming','status':'current'})
        self.assertTrue(ids)
        self.assertTrue(all(r['status']=='current' and r['scope']=='roaming' for r in rows if r['chunk_id'] in ids))
        self.assertFalse(any(r['chunk_id'] in ids for r in rows if r['status']=='archived'))
if __name__=='__main__': unittest.main(verbosity=2)
