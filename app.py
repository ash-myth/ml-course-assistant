import time
import threading
from collections import deque
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()

_lock=threading.Lock()
_log:deque=deque(maxlen=200)

def _record(latency:dict,error:bool=False):
    with _lock:
        _log.append({**latency,"ts":time.time(),"error":error})

def _stats(vals:list)->dict:
    if not vals: return {}
    s=sorted(vals); n=len(s)
    return {"mean_ms":round(sum(s)/n),"p50_ms":s[n//2],"p95_ms":s[min(int(n*0.95),n-1)],"max_ms":s[-1]}

def _metrics()->dict:
    with _lock: log=list(_log)
    if not log: return {"total_requests":0}
    ok=[r for r in log if not r["error"]]
    return {
        "total_requests":len(log),
        "error_count":len(log)-len(ok),
        "success_rate_pct":round(len(ok)/len(log)*100,1),
        "latency":{
            "total":_stats([r["total_ms"] for r in ok]),
            "retrieve":_stats([r["retrieve_ms"] for r in ok]),
            "rerank":_stats([r["rerank_ms"] for r in ok]),
            "llm":_stats([r["llm_ms"] for r in ok]),
        }
    }

@asynccontextmanager
async def lifespan(app:FastAPI):
    print("[startup] Loading models and index...")
    t0=time.time()
    from retrieve import _get_df
    from answer import answer
    _get_df()
    print(f"[startup] Ready in {time.time()-t0:.1f}s")
    yield

app=FastAPI(title="Multilingual ML Lecture RAG",version="2.0.0",lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])

class ChatMessage(BaseModel):
    role:Literal["user","assistant"]
    content:str=Field(...,min_length=1,max_length=2000)

class QueryRequest(BaseModel):
    question:str=Field(...,min_length=3,max_length=500)
    k:int=Field(default=10,ge=1,le=25)
    instructor:str|None=Field(default=None,max_length=80)
    instructors:list[str]|None=Field(default=None,max_length=10)
    lecture_ids:list[str]|None=Field(default=None,max_length=25)
    source_language:Literal["en","hi","hi-en"]|None=None
    diversify:bool=False
    response_lang:Literal["en","hi","hinglish","auto"]="en"
    history:list[ChatMessage]=Field(default_factory=list,max_length=8)
class Source(BaseModel):
    title:str; number:str; timestamp:str; text:str
    instructor:str|None=None
    lecture_id:str|None=None
    url:str|None=None
    video_id:str|None=None
    start_sec:int|None=None
    subject:str|None=None
    source_language:str|None=None
    rerank_score:float|None=None
class QueryResponse(BaseModel):
    answer:str; sources:list[Source]; latency:dict
    confidence:float|None=None
    route:str|None=None
    citation_check:dict|None=None
    response_lang:str|None=None

class IngestRequest(BaseModel):
    youtube_url:str=Field(...,min_length=10,max_length=300)
    instructor:str=Field(default="Unknown",max_length=80)
    title:str|None=Field(default=None,max_length=200)

@app.get("/")
def root(): return {"message":"RAG API is running - POST to /ask"}

@app.get("/health")
def health(): return {"status":"ok"}

@app.get("/corpus")
def corpus():
    from retrieve import corpus_summary
    return corpus_summary()

@app.get("/lectures")
def lectures():
    from retrieve import list_lectures
    items=list_lectures()
    return {"total":len(items),"lectures":items}

@app.get("/metrics")
def metrics(): return _metrics()

@app.post("/ask",response_model=QueryResponse)
def ask(query:QueryRequest):
    from answer import answer
    from src.phase5_generation import detect_language, route_query, verify_citations
    try:
        route=route_query(query.question)
        eff_k=max(query.k,route.recommended_k) if route.complexity=="multi_hop" else query.k
        eff_lang=detect_language(query.question) if query.response_lang=="auto" else query.response_lang
        ans,sources,latency=answer(
            query.question,
            k=eff_k,
            history=[message.model_dump() for message in query.history],
            instructor=query.instructor,
            instructors=query.instructors,
            lecture_ids=query.lecture_ids,
            source_language=query.source_language,
            diversify=query.diversify,
            response_lang=eff_lang,
        )
        _record(latency,error=False)
    except Exception as e:
        _record({"retrieve_ms":0,"rerank_ms":0,"llm_ms":0,"total_ms":0},error=True)
        raise HTTPException(status_code=500,detail=str(e))
    refusal_prefixes=("This topic isn't covered in this course.","I can only answer questions about this ML course.")
    is_ref=ans.strip().startswith(refusal_prefixes)
    response_sources=[] if is_ref else [Source(**s) for s in sources]
    cite_check=None if is_ref else verify_citations(ans,sources)
    return QueryResponse(
        answer=ans,
        sources=response_sources,
        latency=latency,
        route=route.complexity,
        citation_check=cite_check,
        response_lang=eff_lang,
    )

@app.post("/ingest")
def ingest_video(req:IngestRequest):
    """Incrementally ingest a new YouTube lecture (captions -> chunks -> embeddings -> FAISS)."""
    import re, json, subprocess, tempfile
    from pathlib import Path
    import numpy as np, pandas as pd
    from retrieve import _embed_model, _index, _get_df

    m=re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})",req.youtube_url)
    if not m:
        raise HTTPException(status_code=400,detail="Could not parse YouTube video ID from URL.")
    vid=m.group(1)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            ["yt-dlp","--skip-download","--write-subs","--write-auto-subs",
             "--sub-langs","en,en-US,en-IN,en-GB","--sub-format","json3",
             "-o",f"{td}/{vid}.%(ext)s",req.youtube_url],
            capture_output=True,text=True,timeout=90
        )
        files=sorted(Path(td).glob(f"{vid}*.json3"))
        if not files:
            raise HTTPException(status_code=422,detail="No English captions found for this video. Run Whisper offline ingestion for uncaptioned videos.")
        data=json.loads(files[0].read_text(encoding="utf-8",errors="replace"))
        df=_get_df()
        new_num=f"yt_{vid[:6]}"
        title=req.title or f"{req.instructor} ({vid})"
        rows=[]
        for ev in data.get("events",[]):
            if "segs" not in ev: continue
            txt=re.sub(r"\s+"," ","".join(s.get("utf8","") for s in ev["segs"])).strip()
            if not txt or txt=="[Music]": continue
            s=float(ev.get("tStartMs",0))/1000.0
            e=s+max(float(ev.get("dDurationMs",2500))/1000.0,0.5)
            row={"chunk_id":len(df)+len(rows),"number":new_num,"title":title,"start":s,"end":e,"text":txt}
            if "lecture_id" in df.columns: row["lecture_id"]=new_num
            if "video_id" in df.columns: row["video_id"]=vid
            if "instructor" in df.columns: row["instructor"]=req.instructor
            if "url" in df.columns: row["url"]=f"https://www.youtube.com/watch?v={vid}"
            rows.append(row)
        if not rows:
            raise HTTPException(status_code=422,detail="Caption track was empty.")
        new_df=pd.DataFrame(rows)
        from retrieve import EMBED_MODEL, _get_bm25
        prefix="passage: " if "e5" in EMBED_MODEL.lower() else ""
        embs=_embed_model.encode([prefix+t for t in new_df["text"].tolist()],normalize_embeddings=True).astype(np.float32)
        _index.add(embs)
        from retrieve import _CHUNKS_PATH, _INDEX_PATH, clear_caches
        updated=pd.concat([df,new_df],ignore_index=True)
        updated.to_pickle(_CHUNKS_PATH)
        import faiss
        faiss.write_index(_index,_INDEX_PATH)
        clear_caches()
        return {"status":"ingested","video_id":vid,"assigned_number":new_num,"title":title,"chunks_added":len(rows),"total_chunks":len(updated)}