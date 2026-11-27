import math , time ,random 
import torch, torch.nn as nn , torch.nn.functional as F
import matplotlib.pyplot as plt

#Cuda Device indenfication
device ='cuda' if torch.cuda.is_available() else 'cpu'

#the puzzle needs the steps 
LETTERS, DIGITS ='abcdefghijklmnopqrstuvwxyz','0123456789'
chars= list(LETTERS)+list(DIGITS)+ ['=', ',', '?']
stoi={c: i for i, c in enumerate(chars)}
N_NOTES,N_CHAINS=16,4 

def split(n,k):  # n notes cut into k chains, each at least 1 long
    cuts=sorted(random.sample(range(1,n),k-1))
    return [b - a for a, b in zip([0] + cuts, cuts + [n])]

def make_puzzle(max_hops=8, first=None):
    """16 shuffled notes forming 4 separate chains, then a question about every letter.
    `first` forces one chain to be exactly that long."""
    while True:
        lens = [first] + split(N_NOTES - first, N_CHAINS - 1) if first else split(N_NOTES, N_CHAINS)
        if max(lens[1:] if first else lens) <= max_hops: break
    names, digits = random.sample(LETTERS, N_NOTES), random.sample(DIGITS, N_CHAINS)
    notes, qa = [], []
    for n, val in zip(lens, digits):
        ch, names = names[:n], names[n:]
        notes.append((ch[0], val)); qa.append((ch[0], val, 1))
        for i in range(1, n):
            notes.append((ch[i], ch[i - 1])); qa.append((ch[i], val, i + 1))
    random.shuffle(notes); random.shuffle(qa)
    text = ''.join(f'{a}={b},' for a, b in notes) + ''.join(f'{q}?' for q, _, _ in qa)
    return text, qa

def get_batch(B, max_hops, first=None):
    xs, ys, hs = [], [], []
    for _ in range(B):
        text, qa = make_puzzle(max_hops, first)
        xs.append([stoi[c] for c in text])
        y, h = [-100] * len(text), [0] * len(text)   # -100: no answer expected here
        for k, (q, ans, hop) in enumerate(qa):
            pos = 4 * N_NOTES + 2 * k                # answer at the question letter itself
            y[pos], h[pos] = stoi[ans], hop
        ys.append(y); hs.append(h)
    t = lambda v: torch.tensor(v, device=device)
    return t(xs), t(ys), t(hs)

#normal transformers part 
def rope(x):                      # rotary position embedding, x: (B, heads, T, head_dim)
    T, D = x.shape[-2], x.shape[-1]
    freq = 1.0 / (10000 ** (torch.arange(0, D, 2, device=x.device) / D))
    ang = torch.arange(T, device=x.device)[:, None] * freq[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

class Attention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(d // n_head), nn.RMSNorm(d // n_head)
        # short convolutions: each key and value also sees the 3 tokens before it
        self.k_conv = nn.Conv1d(d, d, 4, groups=d, padding=3, bias=False)
        self.v_conv = nn.Conv1d(d, d, 4, groups=d, padding=3, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        k = self.k_conv(k.transpose(1, 2))[..., :T].transpose(1, 2)
        v = self.v_conv(v.transpose(1, 2))[..., :T].transpose(1, 2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        q, k = rope(self.q_norm(q)), rope(self.k_norm(k))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, C))

class MLP(nn.Module):             # SwiGLU
    def __init__(self, d):
        super().__init__()
        h = 64 * math.ceil(8 * d / 3 / 64)
        self.gate, self.up, self.down = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n1, self.attn, self.n2, self.mlp = nn.RMSNorm(d), Attention(d, n_head), nn.RMSNorm(d), MLP(d)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))

#The LOOP block
class LoopBlock(nn.Module):
    def __init__(self, vocab, d=128, n_head=4, n_pre=1, n_loop=2, n_post=1, passes=1):
        super().__init__()
        self.passes = passes
        self.emb = nn.Embedding(vocab, d)
        self.pre  = nn.ModuleList(Block(d, n_head) for _ in range(n_pre))    # runs once
        self.loop = nn.ModuleList(Block(d, n_head) for _ in range(n_loop))   # runs `passes` times
        self.post = nn.ModuleList(Block(d, n_head) for _ in range(n_post))   # runs once
        # the gate that lets one pass talk to the next: x' = keep * x + let_in * message
        self.keep   = nn.Parameter(torch.ones(d))
        self.let_in = nn.Parameter(torch.ones(d))   # starts open
        self.msg_norm = nn.RMSNorm(d)
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx, passes=None):
        passes = passes or self.passes
        x = self.emb(idx)
        for blk in self.pre: x = blk(x)
        start, msg = x, None
        for p in range(passes):
            z = start if msg is None else self.keep * start + self.let_in * self.msg_norm(msg)
            for blk in self.loop: z = blk(z)
            msg = z                               # this pass's result becomes the next pass's message
        x = msg
        for blk in self.post: x = blk(x)
        return self.head(self.norm(x))

    def applications(self, passes=None):
        return len(self.pre) + len(self.loop) * (passes or self.passes) + len(self.post)

#Training
def train(model, steps=3000, B=128, max_hops=8, lr=1e-3, vary_passes=None, log_every=500):
    decay    = [p for p in model.parameters() if p.dim() >= 2]   # weight matrices
    no_decay = [p for p in model.parameters() if p.dim() < 2]    # norms and the gate: leave them alone
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}],
                            lr=lr, betas=(0.9, 0.95))
    t0 = time.time()
    for t in range(steps):
        for g in opt.param_groups:                # warmup, then cosine decay
            g['lr'] = lr * min(1, (t + 1) / 100) * 0.5 * (1 + math.cos(math.pi * t / steps))
        x, y, _ = get_batch(B, max_hops)
        passes = random.randint(*vary_passes) if vary_passes else None
        logits = model(x, passes)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if t % log_every == 0 or t == steps - 1:
            print(f'  step {t:5d}  loss {loss.item():.3f}')
    return time.time() - t0

@torch.no_grad()
def accuracy_by_hops(model, max_hops=12, n=200, passes=None):
    model.eval()
    accs = []
    for h in range(1, max_hops + 1):
        x, y, hs = get_batch(n, max_hops=8, first=h)   # every puzzle has an h-hop chain
        pred = model(x, passes).argmax(-1)
        mask = hs == h
        accs.append((pred[mask] == y[mask]).float().mean().item())
    model.train()
    return accs

if __name__ == "__main__":
    import argparse, json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Legacy 16-note four-chain reproduction (E0)")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="test/results/legacy")
    parser.add_argument("--eval-examples", type=int, default=200)
    parser.add_argument("--variable-depth", action="store_true", help="also reproduce the original 1–6-pass training run")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / f"metrics_seed{args.seed}.json").exists():
        raise FileExistsError(output / f"metrics_seed{args.seed}.json")
    (output / f"config_seed{args.seed}.json").write_text(json.dumps(vars(args), indent=2))
    configs = {
        "plain": dict(n_pre=1, n_loop=2, n_post=1, passes=1),
        "looped": dict(n_pre=1, n_loop=2, n_post=1, passes=4),
        "deep": dict(n_pre=1, n_loop=8, n_post=1, passes=1),
    }
    results = {}
    for name, cfg in configs.items():
        torch.manual_seed(args.seed); random.seed(args.seed)
        model = LoopBlock(len(chars), **cfg).to(device)
        seconds = train(model, steps=args.steps, B=args.batch_size)
        accuracy = accuracy_by_hops(model, n=args.eval_examples)
        results[name] = dict(seed=args.seed, parameters=sum(p.numel() for p in model.parameters()),
                             layer_executions=model.applications(), seconds=seconds,
                             accuracy_by_hop=accuracy, id_accuracy=sum(accuracy[:8])/8,
                             near_ood_accuracy=sum(accuracy[8:])/4)
        torch.save(model.state_dict(), output / f"{name}_seed{args.seed}.pt")
    plt.figure(figsize=(7, 4))
    for name, row in results.items():
        plt.plot(range(1, 13), row["accuracy_by_hop"], marker="o", label=name)
    plt.xlabel("Hops"); plt.ylabel("Accuracy"); plt.ylim(0, 1); plt.legend()
    plt.tight_layout(); plt.savefig(output / f"accuracy_seed{args.seed}.png")
    if args.variable_depth:
        torch.manual_seed(args.seed); random.seed(args.seed)
        flex = LoopBlock(len(chars), n_pre=1, n_loop=2, n_post=1).to(device)
        flex_seconds = train(flex, steps=args.steps, B=args.batch_size, vary_passes=(1, 6))
        flex_accuracy = {str(p): accuracy_by_hops(flex, n=args.eval_examples, passes=p)
                         for p in (1, 2, 3, 4, 6, 8)}
        results["variable_depth"] = dict(seed=args.seed, parameters=sum(p.numel() for p in flex.parameters()),
                                         training_pass_range=[1, 6], seconds=flex_seconds,
                                         accuracy_by_pass_and_hop=flex_accuracy)
        torch.save(flex.state_dict(), output / f"variable_depth_seed{args.seed}.pt")
        plt.figure(figsize=(7, 4))
        for passes, accuracy in flex_accuracy.items():
            plt.plot(range(1, 13), accuracy, marker="o", label=f"{passes} passes")
        plt.xlabel("Hops"); plt.ylabel("Accuracy"); plt.ylim(0, 1); plt.legend()
        plt.tight_layout(); plt.savefig(output / f"variable_depth_seed{args.seed}.png")
    (output / f"metrics_seed{args.seed}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
