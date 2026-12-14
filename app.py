from contextlib import asynccontextmanager
from pathlib import Path
import time
import joblib
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field,ConfigDict

class Batch(BaseModel):
    model_config=ConfigDict(extra='forbid')
    texts:list[str]=Field(min_length=1,max_length=32)

def create_app(bundle=None):
    @asynccontextmanager
    async def lifespan(app):
        if app.state.bundle is None:
            p=Path(__file__).parent/'artifacts/router.joblib'
            if p.exists():app.state.bundle=joblib.load(p)
        yield
    app=FastAPI(title='TicketRoute',version='0.1.0',lifespan=lifespan)
    app.state.bundle=bundle
    @app.get('/health')
    def health():return {'ready':app.state.bundle is not None,'version':'0.1.0'}
    @app.post('/predict')
    def predict(body:Batch):
        if any(not t.strip() or len(t)>8000 for t in body.texts):raise HTTPException(422,'Each document must contain 1-8000 characters')
        b=app.state.bundle
        if b is None:raise HTTPException(503,'Train the local model before serving')
        start=time.perf_counter();p=b['model'].predict_proba(body.texts);rows=[]
        for values in p:
            best=int(values.argmax());confidence=float(values[best]);accepted=confidence>=b['threshold']
            rows.append({'label':b['labels'][best] if accepted else None,'confidence':confidence,'abstained':not accepted})
        return {'version':b['version'],'predictions':rows,'elapsed_ms':1000*(time.perf_counter()-start)}
    return app

app=create_app()
