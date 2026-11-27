import json
import copy
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.data import Tokenizer, collate, generate_split, load_split, make_puzzle, resolve, validate_puzzle
from research.evaluation import evaluate, summarize
from research.model import ModelConfig, RecurrentTransformer
from research.training import TrainConfig, train


class DatasetTests(unittest.TestCase):
    def test_graph_paths_and_tokenization(self):
        tokenizer = Tokenizer()
        for regime in ("fixed_context", "fixed_distractors"):
            for structure in ("chains", "branches"):
                for hop in (1, 8, 12, 16, 24):
                    puzzle = make_puzzle(random.Random(100 + hop), hop, regime=regime, structure=structure, queries=3)
                    validate_puzzle(puzzle)
                    self.assertEqual(puzzle.queries[0]["answer"], resolve(puzzle.assignments, puzzle.queries[0]["query"])[-1])
                    self.assertEqual(len(puzzle.assignments), 64 if regime == "fixed_context" else hop + 32)
                    self.assertEqual(max(len(resolve(puzzle.assignments, name)) - 1 for name in puzzle.assignments), 24)
                    roots = sum(isinstance(source, int) for source in puzzle.assignments.values())
                    terminal_values = [source for source in puzzle.assignments.values() if isinstance(source, int)]
                    self.assertEqual(len(terminal_values), len(set(terminal_values)))
                    leaves = sum(name not in puzzle.assignments.values() for name in puzzle.assignments)
                    self.assertIn(roots, (5, 6))
                    self.assertIn(leaves - roots, (0,) if structure == "chains" else (1, 2, 3))
                    self.assertEqual(tokenizer.decode(tokenizer.encode(puzzle.tokens)), puzzle.tokens)
                    x, y = collate([puzzle], tokenizer)
                    self.assertEqual(int((y != -100).sum()), 3)
                    self.assertEqual(x.shape[1], len(puzzle.tokens))

    def test_reproducible_balanced_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            first, second = Path(temp) / "a.jsonl", Path(temp) / "b.jsonl"
            generate_split(first, "id", 2, 123)
            generate_split(second, "id", 2, 123)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            rows = load_split(first)
            self.assertEqual([sum(q["total_hops"] == h for p in rows for q in p.queries) for h in range(1, 9)], [2] * 8)
            with self.assertRaises(FileExistsError):
                generate_split(first, "id", 2, 123)

    def test_multi_query_training_hop_cap(self):
        puzzle = make_puzzle(random.Random(9), 8, queries=4, max_query_hops=8)
        self.assertEqual(len(puzzle.queries), 4)
        self.assertTrue(all(q["total_hops"] <= 8 for q in puzzle.queries))
        far = make_puzzle(random.Random(9), 17, queries=4, min_query_hops=17, max_query_hops=24)
        self.assertTrue(all(17 <= q["total_hops"] <= 24 for q in far.queries))


class ModelTests(unittest.TestCase):
    def test_modes_intermediates_and_gradients(self):
        x = torch.randint(0, 143, (2, 12))
        for mode in ("original", "direct", "injected", "gated"):
            model = RecurrentTransformer(ModelConfig(d=32, heads=4, pre=1, loop=1, post=1,
                                                      passes=2, recurrence=mode))
            output = model(x, passes=3, return_hidden_states=True,
                           return_intermediate_logits=True, return_gate_values=True)
            self.assertEqual(len(output["hidden_states"]), 3)
            self.assertEqual(len(output["intermediate_logits"]), 3)
            self.assertTrue(torch.allclose(output["logits"], output["intermediate_logits"][-1]))
            output["logits"].sum().backward()
            self.assertIsNotNone(model.emb.weight.grad)
            self.assertEqual(model.applications(3), 5)
            if mode == "gated":
                self.assertEqual(len(output["gate_values"]), 2)
                self.assertTrue(all(0 <= float(g["values"].detach().min()) <= float(g["values"].detach().max()) <= 1 for g in output["gate_values"]))
            with torch.no_grad():
                detached = model(x, return_hidden_states=True, detach_hidden_states=True)
            self.assertFalse(detached["hidden_states"][0].requires_grad)

    def test_original_recurrence_matches_manual(self):
        model = RecurrentTransformer(ModelConfig(d=32, heads=4, pre=1, loop=1, post=1, passes=2))
        x = torch.randint(0, 143, (1, 9))
        with torch.no_grad():
            start = model.pre[0](model.emb(x))
            first = model.loop[0](start)
            second = model.loop[0](model.keep * start + model.let_in * model.msg_norm(first))
            expected = model.head(model.norm(model.post[0](second)))
            self.assertTrue(torch.allclose(model(x), expected, atol=1e-5))


class PipelineTests(unittest.TestCase):
    def test_microbatch_matches_full_batch_update(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            validation = directory / "validation.jsonl"
            generate_split(validation, "validation", 1, 17)
            torch.manual_seed(0)
            full = RecurrentTransformer(ModelConfig(d=32, heads=4, pre=0, loop=1, post=0, passes=1))
            micro = copy.deepcopy(full)
            common = dict(batch_size=4, steps=1, eval_interval=1, seed=8,
                          passes_min=1, passes_max=1, bf16=False)
            train(full, TrainConfig(**common, microbatch_size=4), validation, directory / "full", device="cpu")
            train(micro, TrainConfig(**common, microbatch_size=1), validation, directory / "micro", device="cpu")
            self.assertTrue(all(torch.allclose(a, b, atol=1e-5, rtol=1e-5)
                                for a, b in zip(full.parameters(), micro.parameters())))

    def test_checkpoint_and_paired_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            validation = directory / "validation.jsonl"
            test = directory / "id.jsonl"
            generate_split(validation, "validation", 1, 11)
            generate_split(test, "id", 1, 12)
            torch.manual_seed(0)
            model = RecurrentTransformer(ModelConfig(d=32, heads=4, pre=0, loop=1, post=0, passes=2))
            cfg = TrainConfig(batch_size=2, steps=1, eval_interval=1, seed=4, bf16=False)
            train(model, cfg, validation, directory / "run", device="cpu")
            self.assertTrue((directory / "run" / "best.pt").exists())
            best = torch.load(directory / "run" / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(len(best["validation"]["accuracy_by_hop"]), 8)
            paths = {"id": test, "validation": validation}
            summary = evaluate(model, paths, directory / "evaluation", pass_counts=[1, 2], batch_size=2, device="cpu")
            self.assertEqual(summary["splits"]["id"]["queries"], 8)
            records = [json.loads(x) for x in (directory / "evaluation" / "id_queries.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 8)
            self.assertEqual({tuple(r["passes"]) for r in records}, {("1", "2")})
            with self.assertRaises(FileExistsError):
                evaluate(model, paths, directory / "evaluation", pass_counts=[1, 2], device="cpu")
            (directory / "evaluation" / "summary.json").unlink()
            (directory / "evaluation" / "validation_metrics.json").unlink()
            (directory / "evaluation" / "validation_queries.jsonl").unlink()
            resumed = evaluate(model, paths, directory / "evaluation", pass_counts=[1, 2], batch_size=2, device="cpu", resume=True)
            self.assertEqual(resumed["splits"]["validation"]["queries"], 8)
            with self.assertRaises(ValueError):
                evaluate(model, paths, directory / "evaluation", pass_counts=[1, 3], batch_size=2, device="cpu", resume=True)

    def test_training_resumes_after_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            validation = directory / "validation.jsonl"
            generate_split(validation, "validation", 1, 20)
            torch.manual_seed(3)
            model = RecurrentTransformer(ModelConfig(d=32, heads=4, pre=0, loop=1, post=0, passes=1))
            cfg = TrainConfig(batch_size=2, steps=2, eval_interval=1, seed=3, bf16=False,
                              passes_min=1, passes_max=1)
            original_forward = model.forward
            calls = [0]

            def interrupted(*args, **kwargs):
                calls[0] += 1
                if calls[0] == 3:
                    raise RuntimeError("simulated interruption")
                return original_forward(*args, **kwargs)

            model.forward = interrupted
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                train(model, cfg, validation, directory / "run", device="cpu")
            self.assertTrue((directory / "run" / "last.pt").exists())
            model.forward = original_forward
            result = train(model, cfg, validation, directory / "run", resume=True, device="cpu")
            self.assertEqual(result["completed_steps"], 2)


if __name__ == "__main__":
    unittest.main()
