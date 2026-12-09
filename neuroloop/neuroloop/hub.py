"""Run records on the private Hugging Face model repo (CLAUDE.md Guardrail 16).

The lab session ends after 12 hours and deletes local files, so every run folder is mirrored to
`<repo>/runs/<run-name>-s<seed>/`. Uploads run in a background thread so training never waits.

A checkpoint, its `.sha256` file and the run records saved with it go up in ONE commit. A Hugging Face
commit is atomic, so a file appears on the Hub only when complete; that is the Hub side of "write to a
temporary name, then rename". Old step checkpoints are deleted in that same atomic commit, so the Hub
never holds fewer than KEEP_STEP_CHECKPOINTS valid step checkpoints at any moment.

Hugging Face allows 128 commits per repository per hour (seen 9 Dec 2026: an HTTP 429 ended the
p_valid 0.7 run's final upload). So uploads are grouped (one commit per checkpoint step, per evaluation
chunk, per set of result files), and a commit refused with HTTP 429 is retried after waiting
(RATE_LIMIT_WAITS, about 1.5 hours in all). If every retry fails, the staged copy is kept on disk,
the failure is written to `hub_failed.log` next to it, and `wait()` raises: nothing is dropped silently.

The token is read from the HF_TOKEN environment variable and handed to the client; it is never
printed, logged or saved. Tests use `FolderBackend` (a local folder standing in for the Hub).
"""

from __future__ import annotations

import itertools
import os
import queue
import shutil
import threading
import time
from pathlib import Path

from .train.checkpoint import STEP_RE, CorruptCheckpoint, load_checkpoint_file

DEFAULT_REPO = "kabilash1/hint-latent-cot-runs"
KEEP_STEP_CHECKPOINTS = 2
RATE_LIMIT_WAITS = (60, 120, 300, 600, 900, 900, 900, 900)  # seconds; the hourly window always passes


def is_rate_limit(exc: BaseException) -> bool:
    """True for the Hub's HTTP 429 (too many commits this hour)."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status == 429 or "429 Too Many Requests" in str(exc)


class FolderBackend:
    """A local folder that behaves like the Hub for tests (and for laptop smoke runs)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def put(self, files: dict[str, Path], message: str, delete: list[str] = ()) -> None:
        staged = []
        for remote, local in files.items():
            dst = self.root / remote
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".uploading")
            shutil.copyfile(local, tmp)
            staged.append((tmp, dst))
        for tmp, dst in staged:  # all files of one commit appear together
            os.replace(tmp, dst)
        for r in delete:
            (self.root / r).unlink(missing_ok=True)

    def list(self, prefix: str) -> list[str]:
        base = self.root / prefix
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file()) if base.exists() else []

    def get(self, remote: str, local_dir: Path) -> Path:
        dst = Path(local_dir) / Path(remote).name
        shutil.copyfile(self.root / remote, dst)
        return dst

    def delete(self, remotes: list[str], message: str) -> None:
        for r in remotes:
            (self.root / r).unlink(missing_ok=True)

    def squash(self, message: str) -> None:
        """A folder has no history, so there is nothing to free; counted so tests can see the call."""
        self.squashes = getattr(self, "squashes", 0) + 1


class HFBackend:
    """The private Hugging Face model repo; one `create_commit` per `put` or `delete`."""

    def __init__(self, repo_id: str = DEFAULT_REPO, api=None) -> None:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("HF_TOKEN is not set on this machine. Add it to the lab notebook's secrets "
                             "(do not paste it into chat), then rerun the same command.")
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
        self.api, self.repo_id = api, repo_id

    def put(self, files: dict[str, Path], message: str, delete: list[str] = ()) -> None:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        ops = [CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(l)) for r, l in files.items()]
        ops += [CommitOperationDelete(path_in_repo=r) for r in delete]
        self.api.create_commit(repo_id=self.repo_id, repo_type="model", operations=ops, commit_message=message)

    def list(self, prefix: str) -> list[str]:
        files = self.api.list_repo_files(self.repo_id, repo_type="model")
        return sorted(f for f in files if f.startswith(prefix.rstrip("/") + "/"))

    def get(self, remote: str, local_dir: Path) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo_id, remote, repo_type="model", local_dir=str(local_dir),
                                    token=self.api.token))

    def delete(self, remotes: list[str], message: str) -> None:
        from huggingface_hub import CommitOperationDelete

        ops = [CommitOperationDelete(path_in_repo=r) for r in remotes]
        self.api.create_commit(repo_id=self.repo_id, repo_type="model", operations=ops, commit_message=message)

    def squash(self, message: str) -> None:
        """Compress the repo's git history to one commit: files deleted earlier (old checkpoints) stop
        counting against the 100 GB private quota (within 36 hours, per the Hub docs). The current files
        of every run are kept; only history is lost."""
        self.api.super_squash_history(repo_id=self.repo_id, repo_type="model", commit_message=message)


class RunSync:
    """Mirror one run folder to `runs/<run>/` on the backend, in a background thread."""

    def __init__(self, backend, run_name: str, waits=RATE_LIMIT_WAITS, sleep=time.sleep) -> None:
        self.backend, self.prefix = backend, f"runs/{run_name}"
        self.waits, self.sleep = tuple(waits), sleep
        self._q: queue.Queue = queue.Queue()
        self.errors: list[str] = []
        self._n = itertools.count()  # unique staging names: one file may be queued again before it is sent
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def upload(self, *paths: Path, checkpoint: bool = False, extra=()) -> None:
        """Queue files in one commit: a checkpoint with its .sha256 file, plus `extra` files (run records)."""
        files = {f"{self.prefix}/{Path(p).name}": Path(p) for p in paths}
        if checkpoint:
            for p in paths:
                files[f"{self.prefix}/{Path(p).name}.sha256"] = Path(str(p) + ".sha256")
        files.update({f"{self.prefix}/{Path(p).name}": Path(p) for p in extra})
        self._queue(files, checkpoint)

    def upload_as(self, path: Path, remote_name: str) -> None:
        """Queue one file under runs/<run>/<remote_name> (e.g. results in a sub-folder)."""
        self.upload_group({remote_name: path})

    def upload_group(self, files: dict[str, Path]) -> None:
        """Queue several files, each under runs/<run>/<remote name>, in ONE commit."""
        self._queue({f"{self.prefix}/{r}": Path(p) for r, p in files.items()}, False)

    def _queue(self, files: dict[str, Path], checkpoint: bool) -> None:
        # copy first: the trainer may overwrite best.pt or the history while the upload is queued
        staged = {}
        for remote, local in files.items():
            copy = local.with_name(f"{local.name}.upload{next(self._n)}")
            shutil.copyfile(local, copy)
            staged[remote] = copy
        self._q.put((staged, checkpoint))

    def _work(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                return
            staged, checkpoint = item
            sent = False
            try:
                self._send(staged, checkpoint)
                sent = True
            except Exception as exc:  # noqa: BLE001 - an upload error must not kill training; reported at wait()
                kept = ", ".join(str(c) for c in staged.values())
                self.errors.append(f"{type(exc).__name__}: {exc} (local copies kept: {kept})")
                first = next(iter(staged.values()))
                with open(first.parent / "hub_failed.log", "a") as log:
                    for remote, copy in staged.items():
                        log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{remote}\t{copy}\t"
                                  f"{type(exc).__name__}\n")
                print(f"[hub] upload failed, local copy kept, logged to {first.parent / 'hub_failed.log'}: "
                      f"{type(exc).__name__}", flush=True)
            finally:
                if sent:
                    for copy in staged.values():
                        copy.unlink(missing_ok=True)
                self._q.task_done()

    def _send(self, staged: dict[str, Path], checkpoint: bool) -> None:
        """One commit; old step checkpoints dropped in the same commit; HTTP 429 retried after waiting."""
        delete = self._old_checkpoints(staged) if checkpoint else []
        message = f"{self.prefix}: {', '.join(Path(r).name for r in staged)}"
        for attempt, wait in enumerate((*self.waits, None)):
            try:
                self.backend.put(staged, message, delete=delete)
                return
            except Exception as exc:  # noqa: BLE001
                if wait is None or not is_rate_limit(exc):
                    raise
                print(f"[hub] Hugging Face commit limit reached; retry {attempt + 1}/{len(self.waits)} "
                      f"in {wait} s", flush=True)
                self.sleep(wait)

    def _old_checkpoints(self, staged: dict[str, Path]) -> list[str]:
        """Hub step checkpoints beyond the newest KEEP_STEP_CHECKPOINTS once this commit lands (best/final kept)."""
        names = set(self.backend.list(self.prefix)) | set(staged)
        steps = sorted(((int(m.group(1)), f) for f in names if (m := STEP_RE.match(Path(f).name))), reverse=True)
        old = [f for _, f in steps[KEEP_STEP_CHECKPOINTS:] if f not in staged]
        return old + [f + ".sha256" for f in old]

    def wait(self) -> None:
        """Block until every queued upload has finished; raise if any failed."""
        self._q.join()
        if self.errors:
            raise RuntimeError(f"{len(self.errors)} upload(s) to {self.prefix} failed: {self.errors[-1]}")

    def squash(self) -> None:
        """After a run exits (finished or stopped for the session limit): wait for its uploads, then squash."""
        self.wait()
        self.backend.squash(f"{self.prefix}: squash history (free storage of deleted checkpoints)")

    def close(self) -> None:
        self.wait()
        self._q.put(None)
        self._thread.join()

    def fetch_latest(self, local_dir: Path, map_location="cpu") -> tuple[dict, Path] | None:
        """Download the newest Hub step checkpoint whose hash verifies; None if the Hub has none.

        Raises if checkpoints exist but none verifies: a run must never restart from step 0 silently.
        """
        steps = sorted(((int(m.group(1)), f) for f in self.backend.list(self.prefix)
                        if (m := STEP_RE.match(Path(f).name))), reverse=True)
        local_dir.mkdir(parents=True, exist_ok=True)
        for _, remote in steps:
            path = self.backend.get(remote, local_dir)
            self.backend.get(remote + ".sha256", local_dir)
            try:
                return load_checkpoint_file(path, map_location), path
            except CorruptCheckpoint as exc:
                print(f"[hub] skipping {exc}", flush=True)
        if steps:
            raise SystemExit(f"{self.prefix}: checkpoints exist on the Hub but none passes its hash check; "
                             "not starting from step 0. Inspect the run before continuing.")
        return None
