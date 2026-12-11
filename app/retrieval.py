"""Local embedding, persisted Chroma index, and retrieval strategies."""
from __future__ import annotations
import os, re, sys, math
from pathlib import Path
from types import ModuleType
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
LOCAL_DEPS=ROOT/".deps"
if LOCAL_DEPS.exists(): sys.path.insert(0,str(LOCAL_DEPS))
os.environ.setdefault("HF_HOME",str(ROOT/".models_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("ANONYMIZED_TELEMETRY","False")
os.environ.setdefault("CHROMA_OTEL_GRANULARITY","none")

EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"
INDEX_DIR=ROOT/"data"/"chroma_db"
COLLECTION_NAME="zomato_help_center"


def _otel_noop_shim():
    """Keep Chroma telemetry off if an upstream optional OTel metrics module is absent."""
    name="opentelemetry.exporter.otlp.common._exporter_metrics"
    try:
        __import__(name)
    except ModuleNotFoundError as exc:
        if exc.name not in {"opentelemetry.exporter.otlp.common",name}:
            raise
        parent=ModuleType("opentelemetry.exporter.otlp.common")
        parent.__path__=[]
        child=ModuleType(name)
        child.create_exporter_metrics=lambda *args,**kwargs: None
        sys.modules[parent.__name__]=parent
        sys.modules[name]=child


def load_chromadb():
    _otel_noop_shim()
    import chromadb
    return chromadb


def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def load_cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(CROSS_ENCODER_MODEL,device="cpu")


def load_documents():
    import json
    source=json.loads((ROOT/"data"/"help_center.json").read_text(encoding="utf-8"))
    return [{"doc_id":d["doc_id"],"text":d["text"],"document":f"{d['doc_id']}: {d['text']}",
             "category":d["doc_id"].split("-")[1][:2]} for d in source]


def recursive_character_split(text:str,chunk_size:int=300,separators=("\n\n","\n"," ","")):
    """Small recursive-character splitter; policies remain intact below the chunk size."""
    if len(text)<=chunk_size: return [text]
    sep=next((s for s in separators if s and s in text),"")
    if not sep: return [text[i:i+chunk_size] for i in range(0,len(text),chunk_size)]
    pieces=text.split(sep); out=[]; current=""
    for piece in pieces:
        candidate=(current+sep+piece) if current else piece
        if len(candidate)<=chunk_size: current=candidate
        else:
            if current: out.extend(recursive_character_split(current,chunk_size,separators[separators.index(sep)+1:]))
            current=piece
    if current: out.extend(recursive_character_split(current,chunk_size,separators[separators.index(sep)+1:]))
    return out


def encode_texts(texts,model=None):
    model=model or load_embedding_model()
    vectors=model.encode(list(texts),normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
    return vectors.astype("float32")


def build_index():
    chromadb=load_chromadb(); docs=load_documents(); model=load_embedding_model()
    texts=[d["document"] for d in docs]
    vectors=encode_texts(texts,model)
    dim=model.get_sentence_embedding_dimension()
    norms=(vectors**2).sum(axis=1)**.5
    assert vectors.shape==(len(docs),dim)
    assert np_allclose(norms,1.,atol=1e-6)
    INDEX_DIR.mkdir(parents=True,exist_ok=True)
    client=chromadb.PersistentClient(path=str(INDEX_DIR))
    try: client.delete_collection(COLLECTION_NAME)
    except Exception: pass
    collection=client.create_collection(name=COLLECTION_NAME,metadata={"hnsw:space":"cosine"})
    collection.add(ids=[d["doc_id"] for d in docs],documents=texts,
        metadatas=[{"category":d["category"]} for d in docs],embeddings=vectors.tolist())
    return collection,docs,model,vectors


def np_allclose(a,b,atol):
    import numpy as np
    return bool(np.allclose(a,b,atol=atol,rtol=0))


def open_collection():
    chromadb=load_chromadb()
    client=chromadb.PersistentClient(path=str(INDEX_DIR))
    return client.get_collection(COLLECTION_NAME)


def dense_search(question:str,k=10,where=None,collection=None,model=None):
    collection=collection or open_collection(); model=model or load_embedding_model()
    query=encode_texts([question],model)[0].tolist()
    result=collection.query(query_embeddings=[query],n_results=k,where=where,
        include=["documents","metadatas","distances"])
    docs=[]
    for doc,meta,distance in zip(result["documents"][0],result["metadatas"][0],result["distances"][0]):
        doc_id=doc.split(":",1)[0]
        docs.append({"doc_id":doc_id,"document":doc,"category":meta["category"],
                     "distance":float(distance),"similarity":1-float(distance)})
    return docs


def tokenize(text:str):
    return re.findall(r"[a-z0-9]+",text.lower())


class BM25Index:
    def __init__(self,documents,k1=1.5,b=.75):
        self.documents=documents; self.k1=k1; self.b=b
        self.tokens=[tokenize(d["document"]) for d in documents]
        self.lengths=[len(t) for t in self.tokens]; self.avgdl=sum(self.lengths)/len(self.lengths)
        self.df=Counter(token for doc in self.tokens for token in set(doc)); self.n=len(documents)
        self.idf={t:math.log(1+(self.n-f+.5)/(f+.5)) for t,f in self.df.items()}
    def scores(self,query):
        q=tokenize(query); out=[]
        for tokens,length in zip(self.tokens,self.lengths):
            tf=Counter(tokens); score=0.
            for term in q:
                freq=tf[term]
                if freq:
                    score+=self.idf.get(term,0.)*freq*(self.k1+1)/(freq+self.k1*(1-self.b+self.b*length/self.avgdl))
            out.append(score)
        return out
    def search(self,query,k=10):
        scores=self.scores(query)
        ranked=sorted([(score,i) for i,score in enumerate(scores) if score>0],key=lambda x:(-x[0],self.documents[x[1]]["doc_id"]))[:k]
        return [{**self.documents[i],"score":score} for score,i in ranked]


def retrieve(question,strategy,documents=None,collection=None,model=None,bm25=None,cross_encoder=None,k=10):
    documents=documents or load_documents()
    model=model or load_embedding_model()
    if strategy=="dense": return dense_search(question,k,collection=collection,model=model)
    bm25=bm25 or BM25Index(documents)
    if strategy=="BM25": return bm25.search(question,k)
    dense=dense_search(question,10,collection=collection,model=model)
    lexical=bm25.search(question,10)
    rrf={}
    for rank,doc in enumerate(dense,1): rrf[doc["doc_id"]]=rrf.get(doc["doc_id"],0.)+1/(60+rank)
    for rank,doc in enumerate(lexical,1): rrf[doc["doc_id"]]=rrf.get(doc["doc_id"],0.)+1/(60+rank)
    byid={d["doc_id"]:d for d in documents}
    fused=sorted(rrf,key=lambda doc:(-rrf[doc],doc))[:10]
    results=[{**byid[d],"rrf_score":rrf[d]} for d in fused]
    if strategy=="hybrid_RRF": return results[:k]
    if strategy=="hybrid_crossencoder":
        cross_encoder=cross_encoder or load_cross_encoder()
        scores=cross_encoder.predict([[question,d["document"]] for d in results],show_progress_bar=False)
        return [d for _,d in sorted(zip(scores,results),key=lambda x:(-float(x[0]),x[1]["doc_id"]))][:k]
    raise ValueError(f"unknown retriever: {strategy}")
