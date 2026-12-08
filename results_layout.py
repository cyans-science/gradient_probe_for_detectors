"""
results_layout.py

Purpose
-------
Find a per-hit dump in the training Results/ layout (from 2026-12-07) and
the files it was evaluated on. Shared by build_event_index.py,
gradient_statistics.py, beta_statistics.py and gradient_hit_viewer.py.

Layout written by training_gradient_probe.py and evaluate_gradient_probe.py:
    Results/run/samples.json                  file lists of train / val / test
    Results/eval/<split>/meta.json            files of <split>, batch size, hash
                                              (written by evaluate_gradient_probe.py)
    Results/eval/<split>/epoch<NNN>/metrics.json
    Results/eval/<split>/epoch<NNN>/per_hit/  grad/<location>.csv, beta.csv,
                                              meta.json (written last)
A dump can be given as its per_hit folder, its grad/ folder, its epoch<NNN>
folder, or the link Results/<run>_per_hit. A flat folder of stage CSVs from
the older layout still works, but carries no split.

event_id = position of the event in the evaluation pass over the dump's
split. Which files that pass walked through, first source found:
  1. Results/eval/<split>/meta.json  "files"            (evaluation script)
  2. Results/run/samples.json        "files"[<split>]   (training)
  3. neither: the split rule is replayed (replay_split), as for runs made
     before samples.json existed, e.g. the validation dump of 20261126
     (val = last 20 % of all files, no test split).

Analysis folders, one per dump (run_all.sh):
    runs/<run>/<split>/events.csv, events_meta.json     one index per split,
                                                        shared by its epochs
    runs/<run>/<split>/epoch<NNN>/                      statistics, beta, viewer

cyan.jo, Claude Opus5.5, 2026-12-07
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

# As in training_gradient_probe.py (make_loaders).
TEST_FRACTION = 0.1
VAL_FRACTION = 0.2
DEFAULT_BATCH_SIZE = 10_000
SPLIT_RULE = ("by whole files, as make_loaders / DataCollection.split: test = last "
              "test_fraction of all files, then val = last val_fraction of the "
              "remaining files, train = rest")
EPOCH_DIR = re.compile(r"epoch(\d+)")
MAX_REPORTED = 10


def read_json(path):
    """Content of a JSON file, or None if there is no such file."""
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def sample_list_sha256(samples) -> str:
    """Hash of the ordered sample list, as training_gradient_probe.py writes it."""
    return hashlib.sha256("\n".join(samples).encode("utf-8")).hexdigest()


def replay_split(samples, test_fraction=0.0, val_fraction=VAL_FRACTION) -> dict:
    """train / val / test file lists as make_loaders() cuts them.

    DataCollection.split(1 - fraction) keeps the first int(n * (1 - fraction))
    samples and returns the rest; make_loaders cuts the test files first,
    then the validation files from what remains. test_fraction = 0 is the
    single split of runs made before the test split existed.
    """
    rest, test = list(samples), []
    if test_fraction > 0:
        keep = int(len(rest) * (1. - test_fraction))
        rest, test = rest[:keep], rest[keep:]
    keep = int(len(rest) * (1. - val_fraction))
    return {"train": rest[:keep], "val": rest[keep:], "test": test}


def epoch_tag(epoch) -> str:
    return f"epoch{int(epoch):03d}"


# -----------------------------------------------------------------------------
# One dump
# -----------------------------------------------------------------------------
class Dump:
    """A per-hit dump and what the Results/ layout around it says about it.

    Attributes: per_hit, grad_dir, beta_file (or None), meta (per_hit/
    meta.json or None), and, when the dump sits in Results/eval/<split>/
    epoch<NNN>/: epoch_dir, metrics, split_dir, split_meta, results_dir.
    split, epoch and run are None when nothing records them.
    """

    def __init__(self, path):
        given = Path(path).absolute()
        if not given.is_dir():
            raise FileNotFoundError(f"Dump folder not found: {given}")
        per_hit = given
        if (per_hit / "per_hit").is_dir():           # the epoch<NNN> folder
            per_hit = per_hit / "per_hit"
        if (per_hit / "grad").is_dir():
            grad_dir = per_hit / "grad"
        elif per_hit.name == "grad":
            per_hit, grad_dir = per_hit.parent, per_hit
        else:                                         # older flat probe folder
            grad_dir = per_hit
        self.per_hit, self.grad_dir = per_hit, grad_dir
        self.meta = read_json(per_hit / "meta.json")
        self.beta_file = per_hit / "beta.csv" if (per_hit / "beta.csv").is_file() else None

        # Where the dump really sits (Results/<run>_per_hit is a link into eval/).
        real = per_hit.resolve()
        self.epoch_dir = self.split_dir = self.results_dir = None
        if real.name == "per_hit" and EPOCH_DIR.fullmatch(real.parent.name):
            self.epoch_dir = real.parent
            if self.epoch_dir.parent.parent.name == "eval":
                self.split_dir = self.epoch_dir.parent
                self.results_dir = self.split_dir.parent.parent
        if self.epoch_dir is not None and self.meta is None:
            raise RuntimeError(
                f"{per_hit} has no meta.json: the dump is incomplete (still being "
                "written, or interrupted). Rerun evaluate_gradient_probe.py --per-hit.")
        self.metrics = read_json(self.epoch_dir / "metrics.json") if self.epoch_dir else None
        self.split_meta = read_json(self.split_dir / "meta.json") if self.split_dir else None

        meta, metrics = self.meta or {}, self.metrics or {}
        recorded = meta.get("data_split") or metrics.get("split")
        from_dir = self.split_dir.name if self.split_dir else None
        if recorded and from_dir and recorded != from_dir:
            raise RuntimeError(f"{per_hit}: its meta.json says split {recorded!r}, "
                               f"but it sits in eval/{from_dir}/.")
        self.split = recorded or from_dir

        epoch = meta.get("epoch", metrics.get("epoch"))
        if epoch is None and self.epoch_dir is not None:
            epoch = int(EPOCH_DIR.fullmatch(self.epoch_dir.name).group(1))
        self.epoch = int(epoch) if epoch is not None else None
        self.run = (metrics.get("run") or meta.get("run")
                    or (self.results_dir.parent.name if self.results_dir else None))

    @property
    def label(self) -> str | None:
        """e.g. "test epoch015", for titles and messages."""
        if self.split is None:
            return None
        return self.split + (f" {epoch_tag(self.epoch)}" if self.epoch is not None else "")

    def stage_csvs(self):
        """CSV files in grad_dir (stages, plus beta.csv in a flat folder)."""
        return sorted(self.grad_dir.glob("*.csv"))

    def samples_record(self):
        """(path, content) of the run's samples.json, or (None, None)."""
        if self.results_dir is None:
            return None, None
        for path in (self.results_dir / "run" / "samples.json",
                     self.results_dir / f"{self.run}_samples.json"):  # 2026-12-06 version
            if path.is_file():
                return path, read_json(path)
        return None, None

    def evaluated_files(self) -> dict | None:
        """Files of the evaluation pass, as recorded next to the dump, or None.

        Returns split, files (in pass order), batch_size, samples_sha256,
        test_fraction, val_fraction (None where not recorded) and source.
        None if the dump has no split or nothing records its files: the
        caller then replays the split rule.
        """
        if self.split is None:
            return None
        found = []

        meta = self.split_meta
        if meta:
            nested = meta["split"] if isinstance(meta.get("split"), dict) else {}  # 2026-12-06
            files = meta.get("files", meta.get("test_files", nested.get("files")))
            if isinstance(files, dict):
                files = files.get(self.split)
            if files:
                found.append({
                    "files": list(files),
                    "batch_size": meta.get("batch_size", nested.get("batch_size")),
                    "samples_sha256": meta.get("samples_sha256", nested.get("samples_sha256")),
                    "test_fraction": meta.get("test_fraction", nested.get("test_fraction")),
                    "val_fraction": meta.get("val_fraction", nested.get("val_fraction")),
                    "source": str(self.split_dir / "meta.json"),
                })

        path, record = self.samples_record()
        if record and record.get("files", {}).get(self.split):
            found.append({
                "files": list(record["files"][self.split]),
                "batch_size": record.get("batch_size"),
                "samples_sha256": record.get("samples_sha256"),
                "test_fraction": record.get("test_fraction"),
                "val_fraction": record.get("val_fraction"),
                "source": str(path),
            })

        if not found:
            return None
        if len(found) == 2 and (found[0]["files"] != found[1]["files"]
                                or found[0]["samples_sha256"] != found[1]["samples_sha256"]):
            raise RuntimeError(
                f"{found[0]['source']} and {found[1]['source']} list different "
                f"{self.split} files (other fractions or another .djcdc?); it is not "
                "clear which ones this dump walked through.")
        chosen = found[0]
        dump_hash = (self.meta or {}).get("samples_sha256")
        if dump_hash and chosen["samples_sha256"] and dump_hash != chosen["samples_sha256"]:
            raise RuntimeError(f"{self.per_hit}/meta.json was made on another sample list "
                               f"than {chosen['source']} describes.")
        return {"split": self.split, **chosen}

    def provenance(self) -> dict:
        """What the analysis outputs record about the dump they were made from."""
        meta, metrics = self.meta or {}, self.metrics or {}
        losses = metrics.get("metrics", {})
        return {
            "per_hit": str(self.per_hit),
            "run": self.run,
            "split": self.split,
            "epoch": self.epoch,
            "checkpoint": meta.get("checkpoint", metrics.get("checkpoint")),
            "val_loss_at_selection": meta.get("val_loss_at_selection",
                                              metrics.get("val_loss_at_selection")),
            # On this dump's split; named val_loss_replayed in per_hit/meta.json.
            "loss_on_split": (losses.get(f"{self.split}/L_OC")
                              if f"{self.split}/L_OC" in losses
                              else meta.get("val_loss_replayed")),
            "n_events": meta.get("n_events", metrics.get("n_events")),
            "samples_sha256": meta.get("samples_sha256", metrics.get("samples_sha256")),
            "bn_frozen": meta.get("bn_frozen", metrics.get("bn_frozen")),
            "locations": meta.get("locations"),
        }


def resolve_dump(path):
    """Dump of --dump-dir (alias --probe-dir), or None if not given."""
    return Dump(path) if path is not None else None


# -----------------------------------------------------------------------------
# events.csv and its agreement with a dump
# -----------------------------------------------------------------------------
def find_event_index(run_dir, explicit=None) -> Path:
    """events.csv for an analysis folder.

    explicit if given, else <run_dir>/events.csv, else the split folder's
    <run_dir>/../events.csv (one index per split, shared by its epochs).
    Returns <run_dir>/events.csv if neither exists; the caller reports it.
    """
    if explicit is not None:
        return Path(explicit)
    run_dir = Path(run_dir)
    for directory in (run_dir, run_dir.parent):
        if (directory / "events.csv").is_file():
            return directory / "events.csv"
    return run_dir / "events.csv"


def index_problem(events_meta, dump) -> str | None:
    """Why the index (its events_meta.json) cannot belong to this dump, or None.

    Compares split, files and batch size where both sides record them; an
    events_meta.json written before 2026-12-07 records none of them, and
    only the hit counts (check_hit_counts) can tell.
    """
    if events_meta is None or dump is None:
        return None
    built = events_meta.get("evaluated_files") or {}
    if dump.split and built.get("split") and built["split"] != dump.split:
        return (f"the index was built for the {built['split']} split, "
                f"the dump is from the {dump.split} split")
    files = dump.evaluated_files()
    if files and built.get("files") and files["files"] != built["files"]:
        return (f"the index was built for other {dump.split} files than the dump "
                f"walked through ({files['source']})")
    if (files and files.get("batch_size") and built.get("batch_size")
            and int(files["batch_size"]) != int(built["batch_size"])):
        return (f"the index was built with batch size {built['batch_size']}, "
                f"the dump with {files['batch_size']}")
    return None


def check_hit_counts(expected, event_ids, n_events=None) -> dict:
    """Check L1: rows per event_id in a dump CSV == hits per event_id in the index.

    expected: hits of event_id 0, 1, ... from events.csv (n_hits, by event_id).
    event_ids: the event_id column of any one CSV of the dump.
    n_events: events the dump reports in its meta.json (counts empty events
    too), compared with the length of the index if given.
    """
    expected = np.asarray(expected, dtype=np.int64)
    event_ids = np.asarray(event_ids, dtype=np.int64)
    result = {"probe_rows": int(event_ids.size), "index_events": int(expected.size)}
    if n_events is not None:
        result["dump_events"] = int(n_events)
    if event_ids.size == 0:
        return {**result, "status": "failed", "reason": "the dump CSV has no rows"}
    if event_ids.min() < 0:
        return {**result, "status": "failed", "reason": "negative event_id in the dump"}
    observed = np.bincount(event_ids, minlength=expected.size)
    if observed.size > expected.size:
        return {**result, "status": "failed",
                "reason": (f"the dump reaches event_id {int(event_ids.max())}, "
                           f"the index has only {expected.size} events")}
    if n_events is not None and int(n_events) != expected.size:
        return {**result, "status": "failed",
                "reason": f"the dump has {int(n_events)} events, the index {expected.size}"}
    bad = np.flatnonzero(observed != expected)
    if bad.size == 0:
        return {**result, "status": "passed"}
    return {**result, "status": "failed",
            "reason": f"{bad.size} event_ids differ in hit count",
            "mismatched_event_ids": [int(i) for i in bad[:MAX_REPORTED]],
            "index_hits": [int(expected[i]) for i in bad[:MAX_REPORTED]],
            "dump_rows": [int(observed[i]) for i in bad[:MAX_REPORTED]]}
