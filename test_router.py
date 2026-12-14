import numpy as np
from fastapi.testclient import TestClient
from app import create_app
from train import clean_unique,choose_threshold

class Model:
    def predict_proba(self,texts):return np.asarray([[.9,.1] if 'space' in t else [.5,.5] for t in texts])

def client():return TestClient(create_app({'model':Model(),'threshold':.8,'labels':['space','other'],'version':'test'}))

def test_abstention_and_label_are_explicit():
    r=client().post('/predict',json={'texts':['space mission','uncertain']})
    assert r.status_code==200
    assert r.json()['predictions'][0]['label']=='space'
    assert r.json()['predictions'][1]['abstained'] and r.json()['predictions'][1]['label'] is None

def test_invalid_batch_and_empty_document_rejected():
    assert client().post('/predict',json={'texts':[]}).status_code==422
    assert client().post('/predict',json={'texts':[' ']}).status_code==422
    assert client().post('/predict',json={'texts':['x']*33}).status_code==422

def test_normalized_duplicates_and_empty_removed():
    x,y,_,n=clean_unique(['Hello world',' hello WORLD ',''],[0,0,1])
    assert len(x)==1 and n==2

def test_threshold_can_reject_all_if_budget_cannot_be_met():
    p=np.tile([.9,.1],(40,1));y=np.ones(40)
    assert choose_threshold(p,y)>1
