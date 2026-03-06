from fastapi import FastAPI
from pydantic import BaseModel
from utils import DataProcessor
from engine import SemanticEngine, SemanticCache
import numpy as np

app = FastAPI(title="Semantic Search API")

# Initialize state

corpus = DataProcessor.load_dataset("./20_newsgroups/20_newsgroups")
engine = SemanticEngine(corpus)
cache = SemanticCache(threshold=0.90)

class Query(BaseModel):
    query: str

@app.post("/query")
async def search(payload: Query):
    q_emb = engine.encoder.encode(payload.query)
    
    # Check Cache
    cached_result, score = cache.query(payload.query, q_emb)
    if cached_result:
        return {
            "query": payload.query,
            "cache_hit": True,
            "matched_query": cached_result['query_text'],
            "similarity_score": score,
            "result": cached_result['result'],
            "dominant_cluster": int(cached_result['cluster'])
        }
    
    # Vector Search on Cache Miss
    search_res = engine.collection.query(query_embeddings=[q_emb.tolist()], n_results=1)
    best_doc = search_res['documents'][0][0]
    
    # Determine Fuzzy Cluster
    probs = engine.gmm.predict_proba([q_emb])[0]
    dominant_cluster = int(np.argmax(probs))
    
    # Update Cache
    cache.add(payload.query, q_emb, best_doc, dominant_cluster)
    
    return {
        "query": payload.query,
        "cache_hit": False,
        "similarity_score": score,
        "result": best_doc,
        "dominant_cluster": dominant_cluster
    }

@app.get("/cache/stats")
async def stats():
    total = cache.hits + cache.misses
    return {
        "total_entries": len(cache.storage),
        "hit_count": cache.hits,
        "miss_count": cache.misses,
        "hit_rate": cache.hits / total if total > 0 else 0
    }

@app.delete("/cache")
async def clear():
    cache.storage = []
    cache.hits = 0
    cache.misses = 0
    return {"message": "Cache cleared"}