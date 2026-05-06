from gensim.models import KeyedVectors

# 1. Load embeddings
emb_path = "cvd_rdf2vec_enhanced.txt"
kv = KeyedVectors.load_word2vec_format(emb_path, binary=False)

# 2. Inspect overall stats
print("Total tokens:", len(kv))
print("Vector size:", kv.vector_size)

# 3. Peek at one vector
iri = "http://www.example.org/cardio#hasAge"
vec = kv[iri]
print(f"\nFirst 5 dims of {iri}: {vec[:5]}")

# 4. Top‑5 neighbors for sanity
print("\nTop‑5 neighbors of hasAge:")
for nbr, score in kv.most_similar(iri, topn=5):
    print(" ", nbr.split("#")[-1], f"(cosine {score:.3f})")