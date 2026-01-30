# scripts/gen_shard_json.py
import faiss, json, argparse
p = argparse.ArgumentParser()
p.add_argument("--index", default="US_2024_ALL.faiss")
p.add_argument("--shard_id", default="US_2024_ALL")
p.add_argument("--metric", default="l2")
p.add_argument("--out", default="US_2024_ALL.json")
args = p.parse_args()

idx = faiss.read_index(args.index)
base = getattr(idx, 'index', idx)
conf = {
  "shard_id": args.shard_id,
  "index_path": f"/srv/faiss/{args.index}",
  "dim": int(getattr(base, 'd', 0)),
  "metric": args.metric,
  "trained": bool(getattr(base, 'is_trained', True)),
}

t = type(base).__name__
if "IVFPQ" in t:
  conf.update({
    "type": "IVF_PQ",
    "use_opq": isinstance(idx, faiss.IndexPreTransform),
    "nlist": int(getattr(base, 'nlist', 0)),
    "m": int(base.pq.M),
    "bits": int(base.pq.nbits),
  })
elif "IVFFlat" in t:
  conf.update({
    "type": "IVF_FLAT",
    "use_opq": isinstance(idx, faiss.IndexPreTransform),
    "nlist": int(getattr(base, 'nlist', 0))
  })
else:
  conf.update({
    "type": "FLAT",
    "use_opq": False,
    "nlist": 0, "m": 0, "bits": 0
  })

with open(args.out, "w") as f:
  json.dump(conf, f, indent=2)
print(f"[gen_shard_json] wrote {args.out}")
