# scripts/build_ivfpq.py
import os, json, math, numpy as np
from tqdm import tqdm
import faiss

CACHE_DIR = "data/cache/us_2024"
VEC_PATH  = os.path.join(CACHE_DIR, "vectors.npy")
ID_PATH   = os.path.join(CACHE_DIR, "ids.npy")
OUT_FAISS = "US_2024_ALL.faiss"
OUT_IDMAP = "US_2024_ALL.idmap.jsonl"

# Hyperparams
d = 384
metric = "l2"        # or "ip"
use_opq = False
m = 16
nbits = 8
nlist = 4096         # rule of thumb: min(16384, max(1024, int(4*sqrt(N))))

print(f"[ivfpq] loading {VEC_PATH}")
xb = np.load(VEC_PATH).astype("float32")
ids = np.load(ID_PATH, allow_pickle=True)
N = xb.shape[0]
assert xb.shape[1] == d, (xb.shape, d)
print(f"[ivfpq] N={N}, d={d}")

# Optionally auto-tune nlist by N
auto_nlist = min(16384, max(1024, int(4*math.sqrt(max(N,1)))))
if nlist is None:
    nlist = auto_nlist
print(f"[ivfpq] nlist={nlist} (auto suggestion={auto_nlist})")

def str_to_int64(s: str) -> np.int64:
    return np.int64(abs(hash(s)) & 0x7fffffffffffffff)

id_int = np.array([str_to_int64(x) for x in ids], dtype="int64")

metric_type = faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT
quantizer = faiss.IndexFlatL2(d) if metric == "l2" else faiss.IndexFlatIP(d)
ivfpq = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits)
ivfpq.metric_type = metric_type

index = ivfpq
if use_opq:
    opq = faiss.OPQMatrix(d, m)
    index = faiss.IndexPreTransform(opq, ivfpq)

# Train
train_sz = min(100_000, N)
rng = np.random.RandomState(123)
perm = rng.permutation(N)[:train_sz]
xtrain = xb[perm].copy(order="C")
print(f"[ivfpq] training on {train_sz} / {N}")
index.train(xtrain)

# Add in batches
bs = 50_000
for s in tqdm(range(0, N, bs), desc="[ivfpq] adding"):
    e = min(N, s+bs)
    index.add_with_ids(xb[s:e], id_int[s:e])

faiss.write_index(index, OUT_FAISS)
print(f"[ivfpq] wrote {OUT_FAISS}")

with open(OUT_IDMAP, "w") as f:
    for s, i64 in zip(ids, id_int):
        f.write(json.dumps({"id64": int(i64), "ext_id": str(s)}) + "\n")
print(f"[ivfpq] wrote {OUT_IDMAP}")

# Print summary
base = ivfpq
print(f"[ivfpq] summary: nlist={getattr(base, 'nlist', None)} m={getattr(base, 'pq', None) and base.pq.M} nbits={getattr(base, 'pq', None) and base.pq.nbits} use_opq={use_opq}")
