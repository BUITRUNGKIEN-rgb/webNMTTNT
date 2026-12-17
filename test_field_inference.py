"""Kiểm tra logic TTA/API bằng model giả lập (không đo độ chính xác bệnh)."""
import unittest
from unittest.mock import patch
from pathlib import Path
from io import BytesIO
import tempfile

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
import web_ai_benh_la_cay as web
from field_inference import field_views, image_quality, summarize_views, validate_probabilities


def scores(index, certainty=.9):
    p=np.full(10,(1-certainty)/9)
    p[index]=certainty
    return p


class Output:
    def __init__(self,p):
        self.p=p
    def numpy(self):
        return self.p[None,:]


class Model:
    def __init__(self,outputs):
        self.outputs=iter(outputs)
    def __call__(self,x,training=False):
        return Output(next(self.outputs))


def sample():
    rng=np.random.default_rng(42)
    return Image.fromarray(rng.integers(20,231,(160,240,3),dtype=np.uint8))


class TestField(unittest.TestCase):
    def test_views(self):
        source=sample()
        variants=list(field_views(source))
        self.assertEqual(len(variants),5)
        self.assertIs(variants[0][1],source)
        self.assertEqual(variants[2][1].size,(160,240))
        self.assertLess(variants[3][1].width,source.width)
    def test_consensus(self):
        p,d=summarize_views([scores(4)]*4+[scores(1)])
        self.assertTrue(d['accepted'])
        self.assertEqual(d['candidate_id'],4)
        self.assertEqual(d['votes'],4)
        self.assertAlmostEqual(p.sum(),1)
    def test_reject_disagreement(self):
        _,d=summarize_views([scores(0)]*3+[scores(1)]*2)
        self.assertFalse(d['accepted'])
        self.assertEqual(d['votes'],3)
    def test_reject_low_confidence(self):
        _,d=summarize_views([scores(2,.45)]*5)
        self.assertFalse(d['accepted'])
    def test_quality(self):
        issues,hints=image_quality(Image.new('RGB',(40,40),'white'))
        self.assertTrue(issues)
        self.assertTrue(hints)
        _,d=summarize_views([scores(2)]*5,issues)
        self.assertFalse(d['accepted'])
    def test_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            validate_probabilities(np.ones(10))
    def test_api_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'model.keras'
            checkpoint.touch()
            buf=BytesIO()
            sample().save(buf,format='PNG')
            img=buf.getvalue()
            with patch.dict(web.MODELS,{'mobilenetv2':checkpoint}),patch.object(web,'prepare',return_value=(None,None)):
                client=TestClient(web.app)
                self.assertEqual(client.get('/').status_code,200)
                def run(mode,outputs,explain=False):
                    with patch.object(web,'load_model',return_value=Model(outputs)):
                        return client.post('/api/predict',files={'image':('test.png',img,'image/png')},data={'mode':mode,'explain':str(explain).lower()})
                r=run('field',[scores(4)]*5)
                self.assertEqual(r.status_code,200)
                self.assertTrue(r.json()['accepted'])
                self.assertEqual(r.json()['views'],5)
                r=run('field',[scores(4)]*3+[scores(3)]*2,True)
                self.assertEqual(r.status_code,200)
                self.assertFalse(r.json()['accepted'])
                self.assertIsNone(r.json()['label'])
                self.assertIsNone(r.json()['gradcam'])
                r=run('original',[scores(4,.3)])
                self.assertEqual(r.status_code,200)
                self.assertEqual(r.json()['views'],1)
                self.assertEqual(r.json()['label'],web.NAMES[4])
                r=run('wrong',[])
                self.assertEqual(r.status_code,400)
                r=client.post('/api/predict',files={'image':('bad.png',b'bad','image/png')})
                self.assertEqual(r.status_code,400)


if __name__=='__main__':
    unittest.main()
