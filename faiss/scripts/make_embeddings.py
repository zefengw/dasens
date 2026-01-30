# scripts/make_embeddings.py
import os, json, numpy as np, pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

TSV_PATH = "data/consolidated_patents_20250724_152720.tsv"
OUT_DIR  = "data/cache/us_2024"
MODEL_ID = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

os.makedirs(OUT_DIR, exist_ok=True)

print(f"[make_embeddings] reading {TSV_PATH}")
df = pd.read_csv(TSV_PATH, sep="\t", dtype=str).fillna("")

# Column resolution
def pick_col(candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

pid_col   = pick_col(["patent_id", "publication_number", "pub_id"])
title_col = pick_col(["patent_title", "title"])
abs_col   = pick_col(["patent_abstract(embedding)", "patent_abstract", "abstract"])
claim_col = pick_col(["claim_text(embedding)", "claim_text", "claims"])

if not pid_col:
    raise SystemExit("No patent_id-like column found.")

def is_independent_claim(txt: str) -> bool:
    t = (" " + txt.strip().lower() + " ")
    return (" of claim " not in t) and (" claim " not in t)

chunks, ids = [], []

groups = df.groupby(pid_col)
for pid, g in tqdm(groups, desc="chunking"):
    title = (g[title_col].iloc[0].strip() if title_col else "")
    abst  = (g[abs_col].iloc[0].strip() if abs_col else "")

    if title or abst:
        text = f"[TITLE] {title}\n[ABSTRACT] {abst}"
        chunks.append(text[:2000])
        ids.append(f"{pid}#ABST")

    if claim_col:
        # Handle string field with multiple claims or multiple rows with one claim each
        claim_series = g[claim_col]
        all_claims = []
        for v in claim_series:
            if isinstance(v, str) and "||" in v:
                all_claims.extend([c.strip() for c in v.split("||") if c.strip()])
            elif isinstance(v, str) and v.strip():
                all_claims.append(v.strip())
        indeps = [c for c in all_claims if is_independent_claim(c)]
        for i, c in enumerate(indeps[:3]):
            text = f"[TITLE] {title}\n[CLAIM] {c}"
            chunks.append(text[:2000])
            ids.append(f"{pid}#CL{i+1}")

print(f"[make_embeddings] built {len(chunks)} chunks")

print(f"[make_embeddings] loading model: {MODEL_ID}")
model = SentenceTransformer(MODEL_ID)
vecs = model.encode(chunks, batch_size=128, show_progress_bar=True, normalize_embeddings=False)
vecs = np.asarray(vecs, dtype="float32")

np.save(os.path.join(OUT_DIR, "vectors.npy"), vecs)
np.save(os.path.join(OUT_DIR, "ids.npy"), np.array(ids, dtype=object))
with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
    json.dump({"count": int(vecs.shape[0]), "dim": int(vecs.shape[1]), "model": MODEL_ID}, f)
print(f"[make_embeddings] done: {vecs.shape}")
