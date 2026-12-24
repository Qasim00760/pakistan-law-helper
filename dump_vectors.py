import base64, csv, json, numpy as np
from utils.search import Embedder, expand
qs=[r["question"] for f in ("questions","holdout","search_check") for r in csv.DictReader(open(f"tests/{f}.csv",encoding="utf-8"))]
e=Embedder(); 
for tag,t in (("R",qs),("X",[expand(q) for q in qs])):
    v=e.encode([f"query: {x}" for x in t]).astype("float16")
    b=base64.b64encode(v.tobytes()).decode()
    print(tag,v.shape)
    for i in range(0,len(b),3000): print(f"VEC{tag} {b[i:i+3000]}")
