"""Can a critic trained on past generations' rollout labels predict the next generation's deviation labels?

Offline test of a learned deviation-value model. Labels are the trainer's own (the judge's value H turns after the
deviation, replay minus base, deviating seat's side). The critic is the policy net fine-tuned by REGRESSION so that
score(alternative) - score(base pick) predicts the label. It trains on the --train corpora (with --val-frac of their
deals held out) and is tested on the --test corpus, which it never sees. Baselines on the test corpus: the untouched
policy's score difference, and the constant "the deviation is worse". The aiming question is answered directly: the
mean label of the test deviations the critic ranks highest, against the mean of all of them.

    python -m tools.deviation_critic_test --train c_frf2w1_g000 c_frf2w1_g010 c_frf2w1_g018 --test c_frf2w1_g019 \
        --init checkpoints/frf2w1/gen018.pt

Reads kept corpora; writes nothing but its log (stdout, flushed as it goes).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def labels(corpus, cdir, judge, feed, dev, horizon, TR):
    """The trainer's deviation labels for one corpus, valuing only the rows the labels read."""
    seen = set()

    class _Rec:
        def __init__(self, v):
            self.v = v

        def __getitem__(self, i):
            seen.add(int(i))
            return self.v[i]

        def __len__(self):
            return len(self.v)

    base_cls = TR._ValueAt

    class _Probe(base_cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.v = _Rec(self.v)

    TR._ValueAt = _Probe
    try:
        TR.load_deviations(corpus, cdir / "rollouts.tsv", horizon=horizon, values=np.zeros(len(corpus.game)),
                           tail_v=True)
    finally:
        TR._ValueAt = base_cls
    need = np.array(sorted(seen), dtype=np.int64)
    vals = np.zeros(len(corpus.game), dtype=np.float64)
    vals[need] = TR._succ_values(judge, corpus, feed, need, dev)
    D = TR.load_deviations(corpus, cdir / "rollouts.tsv", horizon=horizon, values=vals, tail_v=True)
    ok = D["greedy"] >= 0
    return {k: D[k][ok] for k in ("rows", "alt", "greedy", "adv", "deal")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--init", type=Path, required=True, help="policy checkpoint the critic starts from")
    ap.add_argument("--label-net", type=Path, default=ROOT / "checkpoints" / "frf2" / "judge_v2_p.pt")
    ap.add_argument("--matrix", default=str(ROOT / "data" / "az" / "card_matrix.bin"))
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--decisive", type=float, default=0.1, help="|label| above which a label counts as decisive")
    from mtg_az import train_speed
    train_speed.add_args(ap)
    a = ap.parse_args()

    import torch
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed
    from tools import train_rnad as T
    from tools import train_rollout as TR

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    sets = {}
    judge = None
    for name in a.train + [a.test]:
        cdir = ROOT / "data" / "az" / name
        corpus = RnadCorpus(cdir)
        feed = NetFeed(torch, dev, corpus, a.matrix)
        if judge is None:
            jk = torch.load(a.label_net, map_location=dev, weights_only=False)
            judge = T.build_net(corpus, feed, dev, jk["trunk_depth"], jk["hidden_dim"])
            judge.load_state_dict(jk["model_state_dict"])
            T.round_big_bf16_(judge)
            judge.eval()
        lab = labels(corpus, cdir, judge, feed, dev, a.horizon, TR)
        sets[name] = (corpus, feed, lab)
        print("%-16s %6d labelled deviations, mean %+.3f, decisive %.0f%%  [%.0fs]" % (
            name, len(lab["rows"]), lab["adv"].mean(), 100 * (np.abs(lab["adv"]) > a.decisive).mean(),
            time.time() - t0), flush=True)
    del judge
    torch.cuda.empty_cache() if dev.type == "cuda" else None

    ck = torch.load(a.init, map_location=dev, weights_only=False)
    c0, f0, _ = sets[a.test]
    net = T.build_net(c0, f0, dev, ck["trunk_depth"], ck["hidden_dim"])
    net.load_state_dict(ck["model_state_dict"])
    T.train_speed.compile_heads(net, a.compile)
    scale = torch.nn.Parameter(torch.tensor(0.1, device=dev))

    def predict(name, idx):
        """score(alt) - score(base) for the label indices idx of one corpus, in that order."""
        corpus, feed, lab = sets[name]
        rows = lab["rows"][idx]
        order = np.argsort(rows, kind="stable")
        out = np.zeros(len(idx), dtype=np.float64)
        pos = 0
        net.eval()
        with torch.no_grad():
            srt = rows[order]
            for b in corpus.iter_batches(srt, 512, shuffle=False):
                d = b.to_torch(torch, dev)
                logits, _ = T.heads(net, feed, d)
                n = len(b.row)
                sel = order[pos:pos + n]
                al = torch.as_tensor(lab["alt"][idx][sel], device=dev)
                gr = torch.as_tensor(lab["greedy"][idx][sel], device=dev)
                ar = torch.arange(n, device=dev)
                out[sel] = (scale * (logits[ar, al] - logits[ar, gr])).float().cpu().numpy()
                pos += n
        return out

    def report(tag, pred, y):
        dec = np.abs(y) > a.decisive
        acc = (np.sign(pred[dec]) == np.sign(y[dec])).mean() if dec.any() else float("nan")
        corr = np.corrcoef(pred, y)[0, 1] if pred.std() > 0 else float("nan")
        k = max(1, len(y) // 10)
        top = np.argsort(-pred)[:k]
        print("  %-28s decisive sign accuracy %.3f (n %d) | corr %+.3f | top-10%% by prediction: mean label %+.3f "
              "(all: %+.3f)" % (tag, acc, dec.sum(), corr, y[top].mean(), y.mean()), flush=True)

    ytest = sets[a.test][2]["adv"]
    all_test = np.arange(len(ytest))
    print("\nTEST %s (never trained on), %d deviations" % (a.test, len(ytest)), flush=True)
    report("constant 'deviation worse'", -np.ones(len(ytest)), ytest)
    report("policy (init) score diff", predict(a.test, all_test), ytest)

    # train / validation split by DEAL, within each training corpus (replay siblings share a deal)
    rng = np.random.default_rng(0)
    tr_idx, va_idx = {}, {}
    for name in a.train:
        deals = sets[name][2]["deal"]
        ud = np.unique(deals)
        va_d = set(rng.choice(ud, size=int(len(ud) * a.val_frac), replace=False).tolist())
        m = np.array([d_ in va_d for d_ in deals])
        tr_idx[name], va_idx[name] = np.nonzero(~m)[0], np.nonzero(m)[0]
    opt = torch.optim.Adam(list(net.parameters()) + [scale], lr=a.lr)
    for ep in range(a.epochs):
        net.train()
        tot, nb = 0.0, 0
        for name in a.train:
            corpus, feed, lab = sets[name]
            idx = rng.permutation(tr_idx[name])
            for s in range(0, len(idx), a.batch):
                chunk = idx[s:s + a.batch]
                rows = lab["rows"][chunk]
                order = np.argsort(rows, kind="stable")
                # ONE batch per chunk (cell_budget=0, never split): `sel` below pairs the batch with the chunk's labels
                for b in corpus.iter_batches(rows[order], len(chunk), shuffle=False, cell_budget=0):
                    d = b.to_torch(torch, dev)
                    logits, _ = T.heads(net, feed, d)
                    sel = chunk[order][:len(b.row)]
                    ar = torch.arange(len(b.row), device=dev)
                    al = torch.as_tensor(lab["alt"][sel], device=dev)
                    gr = torch.as_tensor(lab["greedy"][sel], device=dev)
                    y = torch.as_tensor(lab["adv"][sel], device=dev, dtype=torch.float32)
                    pred = scale * (logits[ar, al] - logits[ar, gr])
                    loss = ((pred.float() - y) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += float(loss)
                    nb += 1
                    break
        vp = np.concatenate([predict(n_, va_idx[n_]) for n_ in a.train])
        vy = np.concatenate([sets[n_][2]["adv"][va_idx[n_]] for n_ in a.train])
        print("\nepoch %d: train mse %.4f [%.0fs]" % (ep + 1, tot / max(1, nb), time.time() - t0), flush=True)
        report("critic, held-out deals", vp, vy)
        report("critic, TEST", predict(a.test, all_test), ytest)


if __name__ == "__main__":
    main()
