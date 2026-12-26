"""Card text -> embedding pipeline: trains a DistilBERT encoder via supervised contrastive
learning on real decklist co-occurrence (Decklists.txt), then serves those embeddings to the
rest of the repo. mtg_az/embeddings.py's CardEmbeddingTable calls this directly at inference
time; mtg_embed/gen_embedding_matrix.py calls it once to bake a static lookup table
(data/az/card_embeddings.bin) that mtg_az/embeddings.py's MatrixEmbeddingTable loads instead,
for a JVM- and startup-cost-free path. index.py/build_index.py/web.py are a separate, standalone
similarity-search demo, not part of that inference path."""
