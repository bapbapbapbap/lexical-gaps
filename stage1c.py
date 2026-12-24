TINY = False
LIB = r'''
import os, sys, json, time, gc, math
import numpy as np, torch
torch.backends.cuda.matmul.allow_tf32 = True
TINY = os.environ["TINY"] == "1"
MODELS = {"pythia": "EleutherAI/pythia-1.4b", "olmo": "allenai/OLMo-2-0425-1B",
          "qwen": "Qwen/Qwen2.5-1.5B", "smol": "HuggingFaceTB/SmolLM2-1.7B"}
NAMES = list(MODELS)
D_SAE = 4096 if TINY else 16384
K = 40
SEEDS = 3
TRAIN_TOK = 400_000 if TINY else 12_000_000
N_EVAL = 300 if TINY else 6000
BUF = 100_000 if TINY else 400_000
BS = 4096
SKIP = 4
OUT = "/kaggle/working"
TMP = "/tmp/lo"
os.makedirs(TMP, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)

def layers_of(m):
    return m.gpt_neox.layers if hasattr(m, "gpt_neox") else m.model.layers

def load(name, dev, truncate=True):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    m = AutoModelForCausalLM.from_pretrained(MODELS[name], torch_dtype=torch.float16).to(dev).eval()
    L = layers_of(m); li = int(round(0.6 * len(L))) - 1
    if truncate:
        base = m.gpt_neox if hasattr(m, "gpt_neox") else m.model
        base.layers = torch.nn.ModuleList(list(L)[: li + 1])
        return tok, base, base.layers[li], li
    return tok, m, L[li], li

def bos_id(tok):
    return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

def encode(tok, texts):
    e = tok(texts, add_special_tokens=False, return_offsets_mapping=True)
    b = bos_id(tok)
    ids = [[b] + x for x in e["input_ids"]]
    ends = [[-1] + [o[1] for o in off] for off in e["offset_mapping"]]
    return ids, ends

def batchify(tok, ids, dev):
    n = max(map(len, ids)); pad = tok.eos_token_id
    x = torch.full((len(ids), n), pad); a = torch.zeros((len(ids), n), dtype=torch.long)
    for i, s in enumerate(ids): x[i, :len(s)] = torch.tensor(s); a[i, :len(s)] = 1
    return x.to(dev), a.to(dev)

class Grab:
    def __init__(s, mod): s.h = mod.register_forward_hook(s.f)
    def f(s, m, i, o): s.x = o[0] if isinstance(o, tuple) else o

@torch.no_grad()
def acts(tok, base, grab, texts, dev):
    ids, ends = encode(tok, texts)
    x, a = batchify(tok, ids, dev)
    base(input_ids=x, attention_mask=a, use_cache=False)
    return grab.x.float(), a, ends

class SAE:
    def __init__(s, d, n, seed, dev):
        g = torch.Generator(device=dev).manual_seed(seed)
        W = torch.randn(n, d, device=dev, generator=g); W /= W.norm(dim=1, keepdim=True)
        s.D = W.clone().requires_grad_(); s.E = W.T.clone().requires_grad_()
        s.be = torch.zeros(n, device=dev, requires_grad=True); s.bd = torch.zeros(d, device=dev, requires_grad=True)
        s.opt = torch.optim.Adam([s.D, s.E, s.be, s.bd], lr=3e-4, betas=(0.9, 0.999))
        s.sc = torch.amp.GradScaler("cuda"); s.since = torch.zeros(n, device=dev); s.n = n; s.step_i = 0
    def pre(s, x): return (x - s.bd) @ s.E + s.be
    def step(s, x, total):
        lr = 8e-4 * min(1, (s.step_i + 1) / 200) * min(1, max(0.02, (total - s.step_i) / (0.2 * total)))
        for g in s.opt.param_groups: g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.float16):
            p = s.pre(x); v, i = p.topk(K, dim=1); v = v.relu()
            z = torch.zeros_like(p).scatter(1, i, v.to(p.dtype)); r = z @ s.D + s.bd
        e = x - r.float(); var = (x - x.mean(0)).pow(2).sum(1).mean()
        loss = e.pow(2).sum(1).mean() / var
        dead = s.since > (100_000 if TINY else 1_000_000)
        if dead.sum() > 256:
            with torch.autocast("cuda", dtype=torch.float16):
                q = p.masked_fill(~dead, -1e4); vv, ii = q.topk(256, dim=1); vv = vv.relu()
                zz = torch.zeros_like(p).scatter(1, ii, vv.to(p.dtype)); rr = zz @ s.D
            aux = (e.detach() - rr.float()).pow(2).sum(1).mean() / var
            if torch.isfinite(aux): loss = loss + aux / 32
        s.opt.zero_grad(); s.sc.scale(loss).backward(); s.sc.unscale_(s.opt)
        torch.nn.utils.clip_grad_norm_([s.D, s.E, s.be, s.bd], 1.0)
        s.sc.step(s.opt); s.sc.update()
        with torch.no_grad():
            s.D /= s.D.norm(dim=1, keepdim=True)
            f = torch.zeros(s.n, device=x.device, dtype=torch.bool); f[i[v > 0]] = True
            s.since += x.shape[0]; s.since[f] = 0
        s.step_i += 1
        return float(e.detach().pow(2).sum(1).mean() / var)
    @torch.no_grad()
    def enc(s, x):
        v, i = s.pre(x).topk(K, dim=1); return v.relu(), i

def aligned(evtexts):
    """Character ends at which every tokenizer has a token boundary, per chunk."""
    from transformers import AutoTokenizer
    sets = None
    for n in NAMES:
        _, ends = encode(AutoTokenizer.from_pretrained(MODELS[n]), evtexts)
        cur = [set(e[SKIP + 1:]) for e in ends]
        sets = cur if sets is None else [a & b for a, b in zip(sets, cur)]
    return [sorted(s) for s in sets]

def run_model(name, dev):
    tr = json.load(open(TMP + "/train.json")); ev = json.load(open(TMP + "/eval.json"))
    al = json.load(open(TMP + "/aligned.json"))
    tok, base, mod, li = load(name, dev); grab = Grab(mod)
    B = 48
    def stream():
        i = 0
        while True:
            t = tr[i:i + B]; i += B
            if not t: i = 0; continue
            t = [u for u, z in zip(t, encode(tok, t)[0]) if len(z) <= 420]
            if not t: continue
            h, a, _ = acts(tok, base, grab, t, dev)
            a = a.bool(); a[:, :SKIP] = False
            yield h[a]
    st = stream()
    X = []; c = 0
    while c < min(200_000, BUF): x = next(st); X.append(x); c += len(x)
    X = torch.cat(X)
    if not torch.isfinite(X).all(): raise RuntimeError(name + ": non-finite activations")
    mu = X.mean(0); Y = X - mu
    _, S, V = torch.pca_lowrank(Y, q=8, center=False, niter=6); pc = V[:, 0]
    share = float((Y @ pc).pow(2).sum() / Y.pow(2).sum())
    Y = Y - (Y @ pc)[:, None] * pc; scale = math.sqrt(X.shape[1]) / float(Y.norm(dim=1).mean())
    log(name, "layer", li, "d", X.shape[1], "PC1 share %.3f" % share, "scale %.3g" % scale)
    del X, Y
    prep = lambda x: (lambda y: (y - (y @ pc)[:, None] * pc) * scale)(x - mu)
    saes = [SAE(mu.numel(), D_SAE, 100 + s, dev) for s in range(SEEDS)]
    total = TRAIN_TOK // BS; done = 0; hist = []
    while done < total:
        X = []; c = 0
        while c < BUF: x = next(st); X.append(prep(x).half()); c += len(x)
        X = torch.cat(X); X = X[torch.randperm(len(X), device=dev)]
        for b in range(0, len(X) - BS + 1, BS):
            if done >= total: break
            x = X[b:b + BS].float(); l = [s.step(x, total) for s in saes]; done += 1
        hist.append([done] + l); log(name, "step", done, "/", total, "unexplained", ["%.3f" % v for v in l],
                                     "dead", [int((s.since > (100_000 if TINY else 1_000_000)).sum()) for s in saes])
        if not all(np.isfinite(l)): raise RuntimeError(name + ": training diverged")
        if not TINY and done > 0.4 * total and max(l) > 0.72: raise RuntimeError(name + ": dictionary explains too little")
    # save dictionaries before anything else can fail
    for s in range(SEEDS):
        torch.save({"D": saes[s].D.detach().half().cpu(), "E": saes[s].E.detach().half().cpu(), "be": saes[s].be.detach().cpu(),
                    "bd": saes[s].bd.detach().cpu(), "mu": mu.cpu(), "pc": pc.cpu(), "scale": scale, "layer": li,
                    "hist": hist, "pc_share": share}, f"{OUT}/sae_{name}_{s}.pt")
    for sae in saes: sae.opt = None; sae.D.grad = sae.E.grad = None
    del X, x; gc.collect(); torch.cuda.empty_cache(); B = 12
    # held-out codes at aligned positions
    V = [[] for _ in saes]; I = [[] for _ in saes]
    for i in range(0, len(ev), B):
        h, a, ends = acts(tok, base, grab, ev[i:i + B], dev)
        for j in range(h.shape[0]):
            m = {e: p for p, e in enumerate(ends[j])}
            pos = torch.tensor([m[e] for e in al[i + j]], device=dev, dtype=torch.long)
            if not len(pos): continue
            x = prep(h[j, pos])
            for s, sae in enumerate(saes):
                v, ix = sae.enc(x); V[s].append(v.half().cpu()); I[s].append(ix.short().cpu())
    for s in range(SEEDS):
        torch.save({"v": torch.cat(V[s]), "i": torch.cat(I[s])}, f"{OUT if s == 0 else TMP}/codes_{name}_{s}.pt")
    log(name, "saved", torch.cat(V[0]).shape)

def dense(c, a, b, dev):
    v = c["v"][a:b].to(dev).float(); i = c["i"][a:b].to(dev).long()
    return torch.zeros(v.shape[0], D_SAE, device=dev).scatter_(1, i, v)

def corr(ca, cb, dev, n, shift=0):
    s = 8192; AB = torch.zeros(D_SAE, D_SAE, device=dev)
    sa = torch.zeros(D_SAE, device=dev, dtype=torch.float64); saa = sa.clone(); sb = sa.clone(); sbb = sa.clone(); N = 0
    if shift: cb = {k: torch.roll(v[:n], shift, 0) for k, v in cb.items()}
    for a in range(0, n, s):
        A = dense(ca, a, min(a + s, n), dev); B = dense(cb, a, min(a + s, n), dev)
        AB += A.T @ B; sa += A.sum(0); saa += A.pow(2).sum(0); sb += B.sum(0); sbb += B.pow(2).sum(0); N += len(A)
    ea = (saa / N - (sa / N) ** 2).clamp_min(1e-12).sqrt(); eb = (sbb / N - (sb / N) ** 2).clamp_min(1e-12).sqrt()
    for q in range(0, D_SAE, 1024):
        AB[q:q + 1024] = ((AB[q:q + 1024].double() / N - torch.outer(sa[q:q + 1024] / N, sb / N)) / torch.outer(ea[q:q + 1024], eb)).float()
    return AB

def compare(pairs, dev, tag):
    res = {}
    C = {n: torch.load(f"{OUT}/codes_{n}_0.pt") for n in NAMES}
    n = len(C[NAMES[0]]["v"])
    for a, b in pairs:
        for kind, sh, m in (("real", 0, n), ("null", 7919 if not TINY else 1009, min(n, 400_000))):
            R = corr(C[a], C[b], dev, m, sh)
            x = R.max(1); y = R.max(0)
            res[f"{a}|{b}|{kind}"] = (x.values.cpu().numpy(), x.indices.cpu().numpy())
            res[f"{b}|{a}|{kind}"] = (y.values.cpu().numpy(), y.indices.cpu().numpy())
            del R
        log("compared", a, b, "median best r %.3f, null %.3f" % (np.median(res[f"{a}|{b}|real"][0]), np.median(res[f"{a}|{b}|null"][0])))
    np.savez(f"{TMP}/cmp_{tag}.npz", **{k + "|" + t: v[j] for k, v in res.items() for j, t in enumerate(("r", "i"))})

if __name__ == "__main__":
    mode, gpu = sys.argv[1], int(sys.argv[2]); dev = f"cuda:{gpu}"; torch.cuda.set_device(gpu)
    bad = 0
    if mode == "train":
        for n in sys.argv[3].split(","):
            try: run_model(n, dev)
            except Exception as e:
                import traceback; traceback.print_exc(); bad = 1
            gc.collect(); torch.cuda.empty_cache()
        sys.exit(bad)
    if mode == "cmp":
        compare([p.split("-") for p in sys.argv[3].split(",")], dev, str(gpu))
'''
import os, sys, json, subprocess, time
os.environ["TINY"] = "1" if TINY else "0"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
open("/tmp/w.py", "w").write(LIB); sys.path.insert(0, "/tmp"); sys.argv = ["x"]
import w, torch, numpy as np, pandas as pd, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
if torch.cuda.device_count() < 2: raise RuntimeError("need two GPUs")

p = hf_hub_download("HuggingFaceFW/fineweb", "sample/10BT/000_00000.parquet", repo_type="dataset", local_dir="/tmp/fw")
need = w.N_EVAL + (4000 if TINY else 60_000); chunks = []
for rb in pq.ParquetFile(p).iter_batches(batch_size=2000, columns=["text"]):
    for t in rb.column(0).to_pylist():
        for j in range(3):  # at most three 1,200-character pieces a page
            c = t[j * 1200:(j + 1) * 1200]
            if len(c) < 1200: break
            k = c.find(" "); c = c[k + 1: c.rfind(" ")]
            if len(c) > 900: chunks.append(c)
    if len(chunks) >= need: break
ev, tr = chunks[: w.N_EVAL], chunks[w.N_EVAL: need]  # pages of the two sets differ except at most one
json.dump(tr, open(w.TMP + "/train.json", "w")); json.dump(ev, open(w.TMP + "/eval.json", "w"))
al = w.aligned(ev); json.dump(al, open(w.TMP + "/aligned.json", "w"))
json.dump({"text": ev, "ends": al}, open(w.OUT + "/eval.json", "w"))
w.log("chunks", len(tr), len(ev), "aligned positions", sum(map(len, al)))

def par(cmds):
    ps = [subprocess.Popen([sys.executable, "/tmp/w.py", *c]) for c in cmds]
    while any(q.poll() is None for q in ps):
        time.sleep(3)
    if any(q.returncode for q in ps):
        print("WORKER FAILED", [q.returncode for q in ps], "files kept:", sorted(os.listdir("/kaggle/working")), flush=True); sys.exit(0)

par([["train", "0", "pythia,qwen"], ["train", "1", "olmo,smol"]])
par([["cmp", "0", "pythia-olmo,pythia-qwen,pythia-smol"], ["cmp", "1", "olmo-qwen,olmo-smol,qwen-smol"]])

Z = {}
for g in (0, 1): Z.update(np.load(f"{w.TMP}/cmp_{g}.npz"))
rows = []
for n in w.NAMES:
    S = [torch.load(f"{w.OUT}/sae_{n}_{s}.pt") for s in range(3)]; D = [s["D"].float().cuda() for s in S]
    cos = [(D[0] @ D[j].T).max(1).values.cpu().numpy() for j in (1, 2)]
    c = torch.load(f"{w.OUT}/codes_{n}_0.pt"); on = c["v"] > 0
    fires = np.bincount(c["i"].long()[on].numpy(), minlength=w.D_SAE)
    df = pd.DataFrame({"model": n, "f": np.arange(w.D_SAE), "fires": fires, "density": fires / len(on), "cos1": cos[0], "cos2": cos[1]})
    for o in w.NAMES:
        if o == n: continue
        for kind in ("real", "null"):
            df[f"r_{kind}_{o}"] = Z[f"{n}|{o}|{kind}|r"]; df[f"i_{kind}_{o}"] = Z[f"{n}|{o}|{kind}|i"]
    rows.append(df)
df = pd.concat(rows); df.to_csv(w.OUT + "/features.csv", index=False)
r = df[[f"r_real_{o}" for o in w.NAMES]].to_numpy(); z = df[[f"r_null_{o}" for o in w.NAMES]].to_numpy()
df["use"] = (df.fires >= (10 if TINY else 40)) & (df.density < 0.05)
df["rep"] = df.use & (df.cos1 >= .7) & (df.cos2 >= .7)
df["shared"] = df.rep & ((np.nan_to_num(r) >= .5).sum(1) >= 2)
df["shared_null"] = df.rep & ((np.nan_to_num(z) >= .5).sum(1) >= 2)
print(df.groupby("model")[["use", "rep", "shared", "shared_null"]].sum())
w.log("done")
