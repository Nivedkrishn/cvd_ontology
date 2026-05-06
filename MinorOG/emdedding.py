import rdflib
import random
import logging
from gensim.models import Word2Vec

# Configure logging
logging.basicConfig(
    format='%(asctime)s %(levelname)s:%(message)s',
    level=logging.INFO
)


def load_ontology(path):
    """Load the OWL file into an RDFLib Graph."""
    g = rdflib.Graph()
    logging.info(f"Parsing ontology from {path}")
    g.parse(path, format='xml')
    logging.info(f"Loaded graph with {len(g)} triples")
    return g


def generate_random_walks(
    graph,
    num_walks=100,
    walk_length=10,
    include_predicates=False,
    include_literals=False,
    domain_ns=None,
    seed=42
):
    """
    Generate random walks over the RDF graph.
    - include_predicates: if True, insert predicate IRIs between subject and object.
    - include_literals: if True, include literal nodes.
    - domain_ns: if set, only include nodes starting with this namespace.
    - seed: for reproducibility.
    Returns: list of walks (each a list of token strings).
    """
    random.seed(seed)
    adj = {}
    for s, p, o in graph:
        s_str, p_str, o_str = str(s), str(p), str(o)
        def ok(node):
            if domain_ns and node.startswith('http'):
                return node.startswith(domain_ns)
            return True
        # direct edges
        if ok(s_str) and ok(o_str):
            adj.setdefault(s_str, []).append(o_str)
            adj.setdefault(o_str, []).append(s_str)
        # optionally include predicate as node
        if include_predicates and ok(p_str):
            adj.setdefault(s_str, []).append(p_str)
            adj.setdefault(p_str, []).append(s_str)
            adj.setdefault(p_str, []).append(o_str)
            adj.setdefault(o_str, []).append(p_str)
    nodes = list(adj)
    walks = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walk = [node]
            current = node
            for _ in range(walk_length - 1):
                neighbors = adj.get(current)
                if not neighbors:
                    break
                current = random.choice(neighbors)
                walk.append(current)
            walks.append(walk)
    logging.info(f"Generated {len(walks)} walks of max length {walk_length}")
    return walks


def train_embeddings(
    walks,
    vector_size=128,
    window=5,
    epochs=5,
    min_count=1,
    sg=1,
    workers=4
):
    """
    Train a Word2Vec model on the provided walks.
    """
    model = Word2Vec(
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        workers=workers
    )
    model.build_vocab(walks)
    logging.info(f"Built vocab of size {len(model.wv)}")
    model.train(
        walks,
        total_examples=model.corpus_count,
        epochs=epochs
    )
    logging.info("Training complete")
    return model


def save_embeddings(model, out_path):
    """Save embeddings in word2vec text format."""
    model.wv.save_word2vec_format(out_path, binary=False)
    logging.info(f"Embeddings saved to {out_path}")


if __name__ == '__main__':
    import os
    BASE = os.path.dirname(os.path.abspath(__file__))
    owl_file = os.path.join(BASE, 'cvd.owl')
    if not os.path.exists(owl_file):
        logging.error(f"Ontology file not found: {owl_file}")
        exit(1)

    # Load ontology
    graph = load_ontology(owl_file)

    # Generate walks
    walks = generate_random_walks(
        graph,
        num_walks=200,
        walk_length=20,
        include_predicates=True,
        include_literals=False,  # set True to include literal nodes
        domain_ns='http://www.example.org/cardio#',
        seed=123
    )

    # Train embeddings
    model = train_embeddings(
        walks,
        vector_size=128,
        window=5,
        epochs=10,
        min_count=1,
        sg=1,
        workers=4
    )

    # Save
    out_file = os.path.join(BASE, 'cvd_rdf2vec_enhanced.txt')
    save_embeddings(model, out_file)