"""Phase 1 verify checks (CLAUDE.md Phase 1) on the main dataset, written to <out_dir>/phase1_verify.json.

The locked confirm split is never opened (Guardrail 1): only its SHA-256 is computed and its counts come from
the manifest; its disjointness holds because every other split's structures map to their own split.

Usage:
    python scripts/verify_data.py --config configs/data.yaml
"""
import argparse
import hashlib, json, sys
from pathlib import Path
import networkx as nx
from neuroloop.data.graphs import Puzzle, adjacency, path_cost
from neuroloop.data.splits import split_of
from neuroloop.utils import load_config, read_jsonl
ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
cfg = load_config(ap.parse_args().config); D = Path(cfg["out_dir"]); fr = cfg["splits"]
man = json.loads((D / "manifest.json").read_text()); out = {}
N = sum(v["n"] for v in man["splits"].values())
out["n_total"] = N
out["split_share_minus_fraction_pp"] = {k: round(100 * (man["splits"][k]["n"] / N - fr[k]), 3) for k in fr}
out["split_counts_ok"] = all(abs(v) <= 1.0 for v in out["split_share_minus_fraction_pp"].values())
hop = man["hop_relations"]; out["hop_share_pct"] = {}
ok = True
for s, c in hop.items():
    if s == "confirm": continue  # counts come from the manifest only; not checked further
    n = sum(c.values()); out["hop_share_pct"][s] = {k: round(100 * v / n, 2) for k, v in c.items()}
    ok &= all(abs(100 * v / n - 100 / 3) <= 2 for v in c.values())
out["hop_balance_ok"] = ok
seen, bad, cross = {}, 0, 0
for s in fr:
    if s == "confirm": continue
    for d in read_jsonl(D / f"{s}.jsonl"):
        p = Puzzle.from_dict(d)
        if split_of(p.structure_id, fr) != s: bad += 1
        if seen.setdefault(p.structure_id, s) != s: cross += 1
out["structures_mapped_to_wrong_split"] = bad
out["structures_in_two_splits_excluding_confirm"] = cross
out["structure_disjoint_ok"] = bad == 0 and cross == 0
diag = {}
for f in sorted((D / "diagnostics").glob("*.jsonl")):
    ps = [Puzzle.from_dict(d) for d in read_jsonl(f)]; errs = 0
    for p in ps:
        adj = adjacency(p)
        errs += path_cost(adj, p.route_x) != p.cost_x or path_cost(adj, p.route_y) != p.cost_y
        errs += (p.cost_x < p.cost_y) != (p.correct == "X")
        errs += p.cost_x == p.cost_y
        g = nx.Graph(); g.add_weighted_edges_from(p.edges)
        errs += nx.dijkstra_path_length(g, p.source, p.target) != min(p.cost_x, p.cost_y)
    name = f.stem
    errs += sum(split_of(p.structure_id, fr) != cfg["diagnostics"]["base_split"] or seen.get(p.structure_id, "val") != "val" for p in ps)
    if name == "equal_hops": errs += sum(p.hop_relation != "equal" for p in ps)
    if name == "more_hops": errs += sum(p.hop_relation != "more" for p in ps)
    if name == "unseen_weights": errs += sum(min(w for *_, w in p.edges) < 10 or max(p.cost_x, p.cost_y) > 99 for p in ps)
    diag[name] = {"n": len(ps), "violations": int(errs)}  # includes structures outside val
out["diagnostics"] = diag
out["diagnostics_ok"] = all(v["n"] == 2000 and v["violations"] == 0 for v in diag.values())
out["manifest_git_commit"] = man.get("git_commit")
out["manifest_sha256"] = hashlib.sha256((D / "manifest.json").read_bytes()).hexdigest()
out["confirm_sha256"] = hashlib.sha256((D / "confirm.jsonl").read_bytes()).hexdigest()  # hash only; contents not read
out["all_ok"] = all(out[k] for k in ("split_counts_ok", "hop_balance_ok", "structure_disjoint_ok", "diagnostics_ok"))
json.dump(out, open(D / "phase1_verify.json", "w"), indent=2); print(json.dumps(out, indent=1)); sys.exit(0 if out["all_ok"] else 1)
