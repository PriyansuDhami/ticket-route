"""Four-topic document routing proxy with separate fit/calibration/threshold splits."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import f1_score,classification_report,accuracy_score

CATEGORIES=['comp.graphics','rec.sport.baseball','sci.space','talk.politics.misc']

def clean_unique(texts,labels,seen=None):
    seen=set() if seen is None else set(seen);out=[];ys=[];removed=0
    for text,label in zip(texts,labels):
        normalized=' '.join(text.split()).casefold()
        if not normalized or normalized in seen:removed+=1;continue
        seen.add(normalized);out.append(text);ys.append(int(label))
    return out,np.asarray(ys),seen,removed

def choose_threshold(probs,actual,error_budget=.10):
    confidence=probs.max(axis=1);predicted=probs.argmax(axis=1);best=1.01
    for threshold in np.linspace(.25,.99,75):
        keep=confidence>=threshold
        if keep.sum()>=30 and float((predicted[keep]!=actual[keep]).mean())<=error_budget:
            best=float(threshold);break
    return best

def run():
    root=Path(__file__).parent
    train=fetch_20newsgroups(subset='train',categories=CATEGORIES,remove=('headers','footers','quotes'),data_home=root/'data/raw',download_if_missing=False)
    test=fetch_20newsgroups(subset='test',categories=CATEGORIES,remove=('headers','footers','quotes'),data_home=root/'data/raw',download_if_missing=False)
    texts,y,seen,removed=clean_unique(train.data,train.target)
    test_texts,yt,_,removed_test=clean_unique(test.data,test.target,seen)
    fitx,restx,fity,resty=train_test_split(texts,y,test_size=.4,stratify=y,random_state=42)
    calx,valx,caly,valy=train_test_split(restx,resty,test_size=.5,stratify=resty,random_state=43)
    base=make_pipeline(TfidfVectorizer(min_df=2,max_df=.98,ngram_range=(1,2),sublinear_tf=True,max_features=40000),LogisticRegression(C=4,max_iter=1500,random_state=42))
    base.fit(fitx,fity)
    calibrated=CalibratedClassifierCV(FrozenEstimator(base),method='sigmoid').fit(calx,caly)
    threshold=choose_threshold(calibrated.predict_proba(valx),valy)
    probs=calibrated.predict_proba(test_texts);pred=probs.argmax(axis=1);keep=probs.max(axis=1)>=threshold
    times=[]
    calibrated.predict_proba(test_texts[:1])
    for text in test_texts[:100]:
        t=time.perf_counter();calibrated.predict_proba([text]);times.append(1000*(time.perf_counter()-t))
    result={'task':'four-topic 20 Newsgroups document-routing proxy, not real support tickets',
        'source_train_rows':len(train.data),'source_test_rows':len(test.data),'removed_empty_or_duplicate_train':removed,
        'removed_empty_or_duplicate_test_including_overlap':removed_test,'fit_rows':len(fitx),'calibration_rows':len(calx),
        'validation_rows':len(valx),'test_rows':len(yt),'macro_f1':float(f1_score(yt,pred,average='macro')),
        'accuracy':float(accuracy_score(yt,pred)),'threshold':threshold,'test_coverage':float(keep.mean()),
        'accepted_error':float((pred[keep]!=yt[keep]).mean()) if keep.any() else None,
        'test_report':classification_report(yt,pred,target_names=train.target_names,output_dict=True),
        'local_single_request_latency_ms_p50':float(np.quantile(times,.5)),
        'local_single_request_latency_ms_p95':float(np.quantile(times,.95)),
        'cleaned_train_sha256':hashlib.sha256(json.dumps(list(zip(texts,y.tolist()))).encode()).hexdigest()}
    artifacts=root/'artifacts';artifacts.mkdir(exist_ok=True)
    joblib.dump({'model':calibrated,'threshold':threshold,'labels':train.target_names,'version':'0.1.0'},artifacts/'router.joblib')
    report=root/'reports';report.mkdir(exist_ok=True)
    (report/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (report/'MODEL_CARD.md').write_text(f"""# TicketRoute model card

Four-topic document routing proxy using 20 Newsgroups. Headers, footers and quotes removed; empty/exact-normalized duplicates removed. Original test data remains held out, excluding normalized overlap with development documents.

Training-only TF-IDF and logistic regression; sigmoid calibration uses a separate split; threshold uses a third development split. No test-based retraining or threshold choice.

Test macro-F1: {result['macro_f1']:.3f}; coverage at validation-selected threshold: {result['test_coverage']:.1%}; accepted error: {result['accepted_error']}. Confidence is not a guarantee or a validated out-of-domain detector. The validation error budget is not guaranteed on test/new data.

Local latency measurements exclude HTTP/network overhead and cold-start loading. This is not a production SLA. Source messages are historical and can contain offensive material; raw content is not redistributed. Do not use this proxy as evidence of actual support-ticket performance. Retraining is required before serving on a clean checkout; only trusted joblib artifacts should be loaded.
""",encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='test_report'},indent=2))

if __name__=='__main__':run()
