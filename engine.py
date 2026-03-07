import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from sklearn.mixture import GaussianMixture


class SemanticEngine:
    def __init__(self, documents, n_clusters=None):
        
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.docs = documents
        self.embeddings = self.encoder.encode(documents, show_progress_bar=True)
        
        # Hyperparameter Tuning for Clustering
        if n_clusters is None:
            self.n_clusters = self._find_optimal_clusters()
        else:
            self.n_clusters = n_clusters
            
        self.gmm = GaussianMixture(n_components=self.n_clusters, covariance_type='full', random_state=42)
        self.gmm.fit(self.embeddings)
        
        # Vector Store for document retrieval
        self.db = chromadb.Client()
        self.collection = self.db.get_or_create_collection("news_corpus")
        self.collection.add(
            embeddings=self.embeddings.tolist(),
            documents=self.docs,
            ids=[str(i) for i in range(len(self.docs))]
        )

    def _find_optimal_clusters(self):
        # Experimenting with BIC (Bayesian Information Criterion)
        # Lower BIC indicates a better fit with fewer parameters
        bics = []
        n_range = [5, 10, 15, 20, 25]
        for n in n_range:
            gmm = GaussianMixture(n_components=n, random_state=42).fit(self.embeddings)
            bics.append(gmm.bic(self.embeddings))
        
        optimal_n = n_range[np.argmin(bics)]
        print(f"Optimal clusters found via BIC: {optimal_n}")
        return optimal_n

class SemanticCache:
    def __init__(self, threshold=0.88):
        self.storage = [] # List of {query_text, embedding, result, cluster}
        self.threshold = threshold
        self.hits = 0
        self.misses = 0

    def query(self, q_text, q_emb, dominant_cluster):
        best_score = -1
        best_match = None
        
        # CLUSTER-AWARE FILTERING: Only look at cache items in the same topic
        relevant_neighborhood = [item for item in self.storage if item['cluster'] == dominant_cluster]
        
        # Check similarity only within that smaller neighborhood
        for entry in relevant_neighborhood:
            score = np.dot(q_emb, entry['emb']) / (np.linalg.norm(q_emb) * np.linalg.norm(entry['emb']))
            if score > best_score:
                best_score = score
                best_match = entry
        
        # Threshold Check
        if best_score >= self.threshold:
            self.hits += 1
            return best_match, float(best_score)
        
        self.misses += 1
        return None, float(best_score)
    
    def add(self, q_text, q_emb, result, cluster):
        self.storage.append({
            'query_text': q_text,
            'emb': q_emb,
            'result': result,
            'cluster': cluster
        })