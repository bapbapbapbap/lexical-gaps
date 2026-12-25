TINY = False
CAP = 60 if TINY else 500   # candidates per model
LIB = r'''
import os, sys, json, time, math, glob, random, re
import numpy as np, torch, pandas as pd
TINY = os.environ["TINY"] == "1"; CAP = int(os.environ["CAP"])
IN = os.path.dirname(glob.glob("/kaggle/input/**/features.csv", recursive=True)[0])
OUT = "/kaggle/working"
MODELS = {"pythia": "EleutherAI/pythia-1.4b", "olmo": "allenai/OLMo-2-0425-1B",
          "qwen": "Qwen/Qwen2.5-1.5B", "smol": "HuggingFaceTB/SmolLM2-1.7B"}
NAMES = list(MODELS); LAB = "Qwen/Qwen3-8B"
T0 = time.time()
if not glob.glob(IN + "/codes_smol_0.pt"): raise RuntimeError("stage 1 files missing")
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
ev = json.load(open(IN + "/eval.json")); TX = ev["text"]; ENDS = ev["ends"]
POS = [(c, j) for c, e in enumerate(ENDS) for j in range(len(e))]
CH = np.array([p[0] for p in POS]); JJ = np.array([p[1] for p in POS])

def candidates():
    df = pd.read_csv(IN + "/features.csv")
    r = np.nan_to_num(df[[f"r_real_{o}" for o in NAMES]].to_numpy())
    use = (df.fires >= 40) & (df.density < 0.05)
    c = .7; t = .5
    ok = use & (df.cos1 >= c) & (df.cos2 >= c) & ((r >= t).sum(1) <= 1)
    d = df[ok]
    return pd.concat([g.sample(min(CAP, len(g)), random_state=0) for _, g in d.groupby("model")]).reset_index(drop=True)

def span(i):
    c, j = POS[i]; e = ENDS[c][j]; b = ENDS[c][j - 1] if j else TX[c].rfind(" ", 0, e - 1) + 1
    if e - b > 40: b = max(b, TX[c].rfind(" ", 0, e - 1) + 1)
    return c, b, e

def show(i, L=220, R=50):
    c, b, e = span(i); t = TX[c]; w = t[b:e]; lead = len(w) - len(w.lstrip())
    return ("..." + t[max(0, b - L):b + lead] + "<<" + t[b + lead:e] + ">>" + t[e:e + R] + "...").replace("\n", " ")

def word(i):
    c, b, e = span(i); return TX[c][b:e].strip().lower()

def per_feature(name, feats):
    C = torch.load(f"{IN}/codes_{name}_0.pt"); v = C["v"].float().numpy(); ix = C["i"].numpy().astype(np.int32)
    want = np.zeros(int(ix.max()) + 2, bool); want[[f for f in feats if f < len(want)]] = True
    r, k = np.nonzero(want[ix] & (v > 0)); fs = ix[r, k]; vs = v[r, k]; o = np.argsort(fs, kind="stable"); r, fs, vs = r[o], fs[o], vs[o]
    s = np.searchsorted(fs, feats); e = np.searchsorted(fs, feats, side="right")
    return {f: (r[a:b], vs[a:b]) for f, a, b in zip(feats, s, e)}

# ---------- does it do anything ----------
def causal(name, gpu, d):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = f"cuda:{gpu}"; tok = AutoTokenizer.from_pretrained(MODELS[name])
    m = AutoModelForCausalLM.from_pretrained(MODELS[name], torch_dtype=torch.float16).to(dev).eval()
    base = m.gpt_neox if hasattr(m, "gpt_neox") else m.model; head = m.get_output_embeddings(); S = torch.load(f"{IN}/sae_{name}_0.pt", weights_only=False)
    D = S["D"].float().to(dev); scale = S["scale"]; pc = S["pc"].to(dev); mod = base.layers[S["layer"]]
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    from transformers import AutoTokenizer as AT
    sh = None
    for n in NAMES:
        t = AT.from_pretrained(MODELS[n]).get_vocab(); s = {w[1:] for w in t if w.startswith("\u0120") and w[1:].isalpha() and w[1:].isascii()}
        sh = s if sh is None else sh & s
    sh = sorted(sh)[:: max(1, len(sh) // 4000)]; vid = torch.tensor([tok.get_vocab()["\u0120" + w] for w in sh], device=dev)
    P = per_feature(name, d.f.tolist()); rng = np.random.default_rng(0); st = {}
    def grab(mm, i, o): st["h"] = (o[0] if isinstance(o, tuple) else o).detach()
    def edit(mm, i, o):
        h = (o[0] if isinstance(o, tuple) else o).clone(); h[torch.arange(len(h), device=dev), st["p"]] += st["d"].to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    NC = 12; pool = None; rows = []; sig = []
    @torch.no_grad()
    def last(x, a, p, delta=None):
        hk = mod.register_forward_hook(edit if delta is not None else grab); st["p"] = p; st["d"] = delta
        z = base(input_ids=x, attention_mask=a, use_cache=False)[0]; hk.remove()
        return head(z[torch.arange(len(x), device=dev), p]).float().log_softmax(-1)
    for q, f in enumerate(d.f.tolist()):
        r, v = P[f]; n = min(NC, len(r)); top = np.argsort(-v)[: n // 2]; rest = np.setdiff1d(np.arange(len(r)), top)
        pick = np.concatenate([top, rng.choice(rest, n - len(top), replace=False)]); rng.shuffle(pick)
        ids = []
        for i in r[pick]:
            c, b, e = span(i); ids.append([bos] + tok(TX[c][:e], add_special_tokens=False)["input_ids"][-256:])
        N = max(map(len, ids)); x = torch.full((n, N), tok.eos_token_id); a = torch.zeros((n, N), dtype=torch.long)
        for i, s in enumerate(ids): x[i, :len(s)] = torch.tensor(s); a[i, :len(s)] = 1
        x, a = x.to(dev), a.to(dev); p = a.sum(1) - 1
        L0 = last(x, a, p); h = st["h"][torch.arange(n, device=dev), p].float()
        pool = h if pool is None else torch.cat([pool, h])[-3000:]
        size = torch.tensor(v[pick], device=dev).float() / scale
        dirs = [-D[f][None].expand(n, -1)]
        for k in range(8):  # 4 plain random directions, 4 random directions with the shape of real activity
            if k < 4: u = torch.randn(D.shape[1], device=dev)
            else: i, j = rng.choice(len(pool), 2, replace=False); u = pool[i] - pool[j]
            u = u - (u @ pc) * pc; dirs.append((u / u.norm())[None].expand(n, -1))
        kl = []
        for g in range(0, 9, 3):
            dd = torch.cat([z * size[:, None] for z in dirs[g:g + 3]])
            L1 = last(x.repeat(3, 1), a.repeat(3, 1), p.repeat(3), dd); K = (L0.exp().repeat(3, 1) * (L0.repeat(3, 1) - L1)).sum(1).view(3, n)
            kl.append(K.cpu())
            if g == 0: dl = L1[:n][:, vid] - L0[:, vid]; dl = dl - dl.mean(1, keepdim=True); full = (L1[:n] - L0).mean(0)
        K = torch.cat(kl).mean(1).numpy(); h1, h2 = dl[: n // 2].mean(0), dl[n // 2:].mean(0)
        rows.append({"model": name, "f": f, "kl": K[0], **{f"kl_iso{i}": K[1 + i] for i in range(4)}, **{f"kl_dat{i}": K[5 + i] for i in range(4)},
                     "half_cos": float(torch.cosine_similarity(h1, h2, 0)), "size": float(size.mean()), "hnorm": float(h.norm(dim=1).mean()),
                     "promotes": " | ".join(tok.decode([t]) for t in (-full).topk(8).indices.tolist())})
        sig.append(dl.mean(0).half().cpu())
        if q % 100 == 0: log("causal", name, q, "/", len(d))
    pd.DataFrame(rows).to_csv(f"{OUT}/causal_{name}.csv", index=False); torch.save({"f": d.f.tolist(), "sig": torch.stack(sig), "words": sh}, f"{OUT}/sig_{name}.pt")

# ---------- can it be put into words ----------
ASK = """Some spots in English web text switch on a hidden detector. Each excerpt below has one such spot, marked << >>. The detector has only seen the text up to and including the marked spot.

{ex}

What do these spots have in common? It could be the marked word itself, its grammar, the topic, the tone, the kind of document, the position in the sentence, something said earlier, or what is likely to come next. Answer with one specific sentence that would let someone else pick out new spots that fit. Give only the sentence."""
JUDGE = """A detector responds to spots in text that fit this description:
{d}

Excerpt, with one spot marked << >>:
{e}

Does the marked spot fit the description? Answer Yes or No."""

def label(gpu, d):
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    dev = f"cuda:{gpu}"; tok = AutoTokenizer.from_pretrained(LAB); tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(LAB, device_map={"": gpu}, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)).eval()
    Y, N = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    @torch.no_grad()
    def gen(ps, temp):
        out = []
        for i in range(0, len(ps), 4):
            z = tok([chat(p) for p in ps[i:i + 4]], return_tensors="pt", padding=True).to(dev)
            kw = dict(do_sample=True, temperature=temp, top_p=.95) if temp else dict(do_sample=False)
            g = m.generate(**z, max_new_tokens=70, pad_token_id=tok.pad_token_id, **kw)[:, z["input_ids"].shape[1]:]
            out += [t.strip().split("\n")[0] for t in tok.batch_decode(g, skip_special_tokens=True)]
        return out
    @torch.no_grad()
    def judge(ps):
        out = []
        for i in range(0, len(ps), 32):
            z = tok([chat(p) for p in ps[i:i + 32]], return_tensors="pt", padding=True).to(dev)
            l = m(**z, logits_to_keep=1).logits[:, -1].float(); out += (l[:, Y] - l[:, N]).cpu().tolist()
        return np.array(out)
    from sklearn.metrics import roc_auc_score
    P = {n: per_feature(n, g.f.tolist()) for n, g in d.groupby("model")}; T = {}
    word_at = None; rng = np.random.default_rng(1); npos = len(POS); byw = {}
    for i in rng.permutation(npos)[: 300_000]: byw.setdefault(word(i), []).append(i)
    items = []
    for _, r in d.iterrows():
        idx, v = P[r.model][r.f]; tr = CH[idx] % 2 == 1; fire = set(idx.tolist()); o = np.argsort(-v)
        A = [i for i in idx[o] if CH[i] % 2 == 1]; H = idx[~tr]
        if len(A) < 6 or len(H) < 5: continue
        H = H[np.argsort(-v[~tr])]; H = H[np.unique(np.linspace(0, len(H) - 1, 10).astype(int))]
        neg = [i for i in rng.integers(0, npos, 40) if i not in fire][:10]
        hard = [i for w in {word(i) for i in H} for i in byw.get(w, [])[:30] if i not in fire and CH[i] % 2 == 0]
        hard = list(rng.permutation(hard)[:10]) if hard else []
        items.append({"model": r.model, "f": int(r.f), "A": A, "H": list(H), "neg": neg, "hard": hard, "tries": []})
    log("to label", len(items))
    def attempt(its, k, donor=None):
        if donor is None:
            ps = []
            for it in its:
                A = it["A"]; top = A[:20]; e = (top[:6] if k == 0 else list(rng.permutation(top)[:6])) + list(rng.permutation(A)[:6])
                ps.append(ASK.format(ex="\n\n".join(f"{j+1}. {show(i)}" for j, i in enumerate(dict.fromkeys(e)))))
            E = gen(ps, 0 if k == 0 else .9)
        else: E = donor
        for it, e in zip(its, E):
            ex = it["H"] + it["neg"] + it["hard"]; s = judge([JUDGE.format(d=e, e=show(i)) for i in ex]); a, b = len(it["H"]), len(it["neg"])
            hp, hn, hh = s[:a], s[a:a + b], s[a + b:]
            it["tries" if donor is None else "ctl"] = (it["tries"] if donor is None else []) + [{"text": e, "bal": float(((hp > 0).mean() + (hn <= 0).mean()) / 2),
                "auc": float(roc_auc_score([1] * a + [0] * b, s[:a + b])), "auc_hard": float(roc_auc_score([1] * a + [0] * len(hh), np.r_[hp, hh])) if len(hh) >= 5 else None}]
    def save():
        json.dump([{k: v for k, v in it.items() if k not in ("neg", "hard")} | {"A": [show(i) for i in it["A"][:12]], "H": [show(i) for i in it["H"]]} for it in items if it["tries"]],
                  open(f"{OUT}/labels_{gpu}.json", "w"))
    for i in range(0, len(items), 8):
        b = items[i:i + 8]; attempt(b, 0)
        for k in (1, 2):
            b2 = [it for it in b if max(t["bal"] for t in it["tries"]) <= .6]
            if b2: attempt(b2, k)
        if i % 80 == 0: save(); log("labeled", i + len(b), "/", len(items), "still unlabeled", sum(max(t["bal"] for t in it["tries"]) <= .6 for it in items if it["tries"]))
    c = items[:100]; attempt(c, 0, donor=[items[(j + 37) % len(items)]["tries"][0]["text"] for j in range(len(c))])
    log("wrong-label control: mean balanced accuracy %.3f" % np.mean([it["ctl"][0]["bal"] for it in c])); save()

if __name__ == "__main__":
    mode, gpu = sys.argv[1], int(sys.argv[2]); torch.cuda.set_device(gpu); d = candidates()
    if mode == "causal":
        bad = 0
        for n in sys.argv[3].split(","):
            try: causal(n, gpu, d[d.model == n])
            except Exception:
                import traceback; traceback.print_exc(); bad = 1
            torch.cuda.empty_cache()
        sys.exit(bad)
    else: label(gpu, d.iloc[gpu::2])
'''
import os, sys, subprocess, time
os.environ.update(TINY="1" if TINY else "0", CAP=str(CAP), TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes"], check=True)
open("/tmp/w2.py", "w").write(LIB)
def par(cmds):
    ps = [subprocess.Popen([sys.executable, "/tmp/w2.py", *c]) for c in cmds]
    while any(q.poll() is None for q in ps):
        time.sleep(3)
    if any(q.returncode for q in ps): print("WORKER FAILED", [q.returncode for q in ps], sorted(os.listdir("/kaggle/working")), flush=True)
import glob, shutil, pandas as pd, numpy as np, torch
fc = glob.glob("/kaggle/input/**/features.csv", recursive=True)
if not fc: raise RuntimeError("no features.csv; inputs: " + str(glob.glob("/kaggle/input/**/*", recursive=True)[:40]))
IN = os.path.dirname(fc[0]); shutil.copy(fc[0], "/kaggle/working/"); df = pd.read_csv(fc[0]); N = ["pythia", "olmo", "qwen", "smol"]
R = {k: np.nan_to_num(df[[f"r_{k}_{o}" for o in N]].to_numpy()) for k in ("real", "null")}
df["use"] = (df.fires >= 40) & (df.density < .05); df["rep"] = df.use & (df.cos1 >= .7) & (df.cos2 >= .7)
for k in R: df["shared_" + k] = df.rep & ((R[k] >= .5).sum(1) >= 2)
print(df.groupby("model")[["use", "rep", "shared_real", "shared_null"]].sum())
print("median best r", {k: round(float(np.median(np.sort(v, 1)[:, 1:])), 3) for k, v in R.items()}, "null max", R["null"].max().round(3))
for n in N: print(n, "unexplained", torch.load(f"{IN}/sae_{n}_0.pt", weights_only=False)["hist"][-1], flush=True)
par([["causal", "0", "pythia,qwen"], ["causal", "1", "olmo,smol"]])
par([["label", "0"], ["label", "1"]])
print("done")
