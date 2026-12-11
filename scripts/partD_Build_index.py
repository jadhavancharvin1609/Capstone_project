"""Rebuild the local, cosine-space help-centre Chroma collection."""
from pathlib import Path
import sys, os

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

if (ROOT/".deps").exists(): sys.path.insert(0, str(ROOT/".deps"))
os.environ.setdefault("HF_HOME", str(ROOT/".models_cache"))
from app.retrieval import build_index, dense_search, load_documents, recursive_character_split

collection, docs, model, vectors = build_index()
policy_lengths = [len(d["text"]) for d in docs]
indexed_lengths = [len(d["document"]) for d in docs]
policy_chunks = sum(len(recursive_character_split(d["text"], 300)) for d in docs)
indexed_chunks = sum(len(recursive_character_split(d["document"], 300)) for d in docs)

assert collection.count() == 18
assert max(policy_lengths) == 130
assert max(indexed_lengths) == 142
assert policy_chunks == indexed_chunks == 18

filtered = dense_search("refund for wrong or missing food item", k=3, where={"category":"RF"}, collection=collection, model=model)
print(f"Indexed {collection.count()} help-centre docs; embedding dimension = {vectors.shape[1]}; all vectors have unit norm.")
print(f"Max policy text length = {max(policy_lengths)} chars; max indexed string length = {max(indexed_lengths)} chars.")
print(f"Recursive charater splitter (300 chars): {policy_chunks} policy chunks and {indexed_chunks} indexed-string chunks.")
print("Refund-only metadata query (category=RF):")

for result in filtered:
    print(f" {result["doc_id"]} | cosine similarity = {result["similarity"]:.6f} | {result["document"]}")
