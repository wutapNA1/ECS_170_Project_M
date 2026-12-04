"""
Text generation (steps 4-4, 4-5).

  python generation.py                      (default path, cell rnn)
  python generation.py --cell lstm --seed "word1 word2 word3"
  python generation.py --cell gru --layers 2 --temp 0.7
  python generation.py --cell lstm --resume       (continue from the last saved epoch)

Trains a word level next-word model, generates text from three starting words,
and measures n-gram overlap between the generated text and the training data.

Everything is saved into --out_dir (default: result/stage_4_result). Progress is saved after every epoch:
  ckpt_gen_<cell>.pt        model and optimizer state (used by --resume)
  history_gen_<cell>.json   per-epoch training loss
  curve_gen_<cell>.png      training loss curve (redrawn every epoch)
If you stop the run midway (Stop button or Ctrl+C), training ends cleanly and the
script still generates a story from the current model.
"""
import argparse, collections, json, os, random
import numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import Generator, tok, dev


def load_text(path):
    """Read one text file, or concatenate every file inside a folder."""
    if os.path.isdir(path):
        parts = []
        for fn in sorted(os.listdir(path)):
            fp = os.path.join(path, fn)
            if fn.startswith(".") or not os.path.isfile(fp):
                continue
            parts.append(open(fp, encoding="utf-8", errors="ignore").read())
        if not parts:
            raise FileNotFoundError(f"No files found in {path}")
        return "\n".join(parts)
    return open(path, encoding="utf-8", errors="ignore").read()


def plot_loss(losses, cell, out_dir):
    fig = plt.figure(figsize=(4.5, 3.2)); plt.plot(losses)
    plt.xlabel("epoch"); plt.ylabel("training loss"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"curve_gen_{cell}.png"), dpi=200); plt.close(fig)


def main(a):
    words = tok(load_text(a.data))
    itos = sorted(set(words)); stoi = {w: i for i, w in enumerate(itos)}
    data = torch.tensor([stoi[w] for w in words])

    # validate the seed before spending time on training
    seed = tok(a.seed)[:3]
    if len(seed) != 3:
        raise SystemExit("--seed must contain exactly three words, for example --seed \"once upon a\"")
    missing = [w for w in seed if w not in stoi]
    if missing:
        raise SystemExit(f"Seed words not in the training vocabulary: {missing}. "
                         f"Common words in the data: {[w for w, _ in collections.Counter(words).most_common(8)]}")
    L = a.seqlen
    starts = torch.arange(0, len(data) - L - 1)

    model = Generator(len(itos), a.cell, a.emb, a.hid, a.layers, a.drop).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    lossf = nn.CrossEntropyLoss()

    os.makedirs(a.out_dir, exist_ok=True)
    ckpt = os.path.join(a.out_dir, f"ckpt_gen_{a.cell}.pt")
    losses, start = [], 0
    if a.resume and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        losses, start = ck["losses"], ck["epoch"]
        print(f"Resumed from {ckpt} at epoch {start}")

    def save_progress(epoch):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "losses": losses, "epoch": epoch}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        with open(os.path.join(a.out_dir, f"history_gen_{a.cell}.json"), "w") as f:
            json.dump({"loss": losses}, f)
        plot_loss(losses, a.cell, a.out_dir)

    try:
        for ep in range(start, a.epochs):
            model.train(); perm = starts[torch.randperm(len(starts))]; tot = n = 0
            for i in range(0, len(perm), a.bs):
                s = perm[i:i + a.bs]
                x = torch.stack([data[j:j + L] for j in s]).to(dev)
                y = torch.stack([data[j + 1:j + L + 1] for j in s]).to(dev)
                opt.zero_grad(); o, _ = model(x)
                loss = lossf(o.reshape(-1, o.size(-1)), y.reshape(-1)); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                tot += loss.item(); n += 1
            losses.append(tot / n)
            print(f"ep {ep+1:3d} loss {losses[-1]:.4f}  perplexity {np.exp(losses[-1]):.2f}", flush=True)
            save_progress(ep + 1)
    except KeyboardInterrupt:
        print(f"\nInterrupted after {len(losses)} completed epochs. Progress is saved; generating from current model.", flush=True)

    if losses:
        plot_loss(losses, a.cell, a.out_dir)

    # generate from the three starting words
    model.eval(); out = list(seed)
    x = torch.tensor([[stoi[w] for w in seed]]).to(dev)
    with torch.no_grad():
        o, h = model(x)
        for _ in range(a.gen_len):
            p = torch.softmax(o[0, -1] / a.temp, -1)
            nxt = torch.multinomial(p, 1).item(); out.append(itos[nxt])
            o, h = model(torch.tensor([[nxt]]).to(dev), h)
    text = " ".join(out)
    print("\nGENERATED:\n", text)
    open(os.path.join(a.out_dir, f"generated_{a.cell}.txt"), "w").write(text)

    # compare with training data
    for n in (2, 3, 4, 5):
        train_ng = set(zip(*[words[i:] for i in range(n)]))
        gen_ng = list(zip(*[out[i:] for i in range(n)]))
        hit = np.mean([g in train_ng for g in gen_ng])
        print(f"{n}-gram overlap with training data: {hit:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/Users/randywu/PycharmProjects/ECS_170_Project_M/data/stage_4_data/text_generation", help="text file, or folder of text files")
    p.add_argument("--cell", default="rnn", choices=["rnn", "lstm", "gru"])
    p.add_argument("--emb", type=int, default=256)
    p.add_argument("--hid", type=int, default=512)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--drop", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seqlen", type=int, default=30)
    p.add_argument("--seed", default="once upon a")
    p.add_argument("--gen_len", type=int, default=200)
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--out_dir", default="/Users/randywu/PycharmProjects/ECS_170_Project_M/result/stage_4_result", help="folder for checkpoints, histories, plots, generated text")
    p.add_argument("--resume", action="store_true", help="continue from ckpt_gen_<cell>.pt if it exists")
    a = p.parse_args()
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    main(a)