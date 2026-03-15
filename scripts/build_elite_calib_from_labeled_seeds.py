#!/usr/bin/env python3
"""
Build elite fixed calibration JSONL files from labeled seed outcomes.

Outputs:
- <out_prefix>_elitevote_<version>.jsonl
- <out_prefix>_elitepatch_<version>.jsonl
and matching .meta.json files.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class PromptInfo:
    text: str
    length: int
    source_index: int
    source_file: str


@dataclass
class PromptScore:
    key: str
    score: float
    good_count: int
    bad_count: int
    bin_idx: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates_root", type=Path, required=True)
    parser.add_argument("--good_seeds", required=True, help="Comma-separated seed list.")
    parser.add_argument("--bad_seeds", required=True, help="Comma-separated seed list.")
    parser.add_argument("--target_samples", type=int, default=1024)
    parser.add_argument(
        "--out_prefix",
        default="calib_data_mix_95_05",
        help="Prefix for input seed files and output elite files.",
    )
    parser.add_argument("--reference_seed", type=int, default=1701)
    parser.add_argument("--quantile_bins", type=int, default=10)
    parser.add_argument("--version_tag", default="v1")
    parser.add_argument(
        "--shuffle_seed",
        type=int,
        default=42,
        help="Deterministic shuffle seed for elitevote output ordering.",
    )
    return parser.parse_args()


def parse_seed_csv(text: str) -> list[int]:
    out: list[int] = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    if not out:
        raise ValueError("Seed list is empty.")
    return out


def seed_file_for(candidates_root: Path, out_prefix: str, seed: int) -> Path:
    exact = candidates_root / f"{out_prefix}_seed{seed}_pool8.jsonl"
    if exact.exists():
        return exact
    pats = sorted(candidates_root.glob(f"{out_prefix}_seed{seed}*.jsonl"))
    if len(pats) == 1:
        return pats[0]
    if len(pats) > 1:
        raise RuntimeError(f"Multiple files for seed={seed}: {[str(p) for p in pats]}")
    raise FileNotFoundError(f"Seed file not found for seed={seed} with prefix={out_prefix}")


def prompt_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            txt = obj.get("text")
            if not isinstance(txt, str) or not txt:
                continue
            length = int(obj.get("length", 0) or 0)
            source_index = int(obj.get("source_index", -1) or -1)
            rows.append(
                {
                    "text": txt,
                    "length": length,
                    "source_index": source_index,
                }
            )
    if not rows:
        raise RuntimeError(f"No valid rows in {path}")
    return rows


def quantile_values(values: list[int], bins: int) -> list[int]:
    values = sorted(values)
    if not values:
        raise ValueError("quantile_values got empty values")
    bins = max(2, int(bins))
    out: list[int] = []
    n = len(values)
    for i in range(1, bins):
        idx = int((n - 1) * (i / bins))
        out.append(int(values[idx]))
    return out


def length_bin(length: int, boundaries: list[int]) -> int:
    return bisect.bisect_right(boundaries, int(length))


def scaled_bin_targets(ref_counts: list[int], target_total: int) -> list[int]:
    ref_total = sum(ref_counts)
    if ref_total <= 0:
        raise ValueError("Reference bin counts are empty.")
    raw = [target_total * c / ref_total for c in ref_counts]
    base = [int(math.floor(x)) for x in raw]
    rem = target_total - sum(base)
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - base[i]), reverse=True)
    for i in order[:rem]:
        base[i] += 1
    return base


def to_output_rows(rows: list[PromptInfo]) -> list[dict[str, Any]]:
    return [
        {
            "text": r.text,
            "length": int(r.length),
            "source_index": int(r.source_index),
        }
        for r in rows
    ]


def write_jsonl_with_meta(
    out_path: Path,
    rows: list[PromptInfo],
    meta: dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Force LF newlines for cross-platform deterministic file hashes.
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in to_output_rows(rows):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    with meta_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    args.candidates_root = args.candidates_root.resolve()
    if not args.candidates_root.exists():
        raise FileNotFoundError(f"candidates_root not found: {args.candidates_root}")

    good_seeds = parse_seed_csv(args.good_seeds)
    bad_seeds = parse_seed_csv(args.bad_seeds)
    if set(good_seeds) & set(bad_seeds):
        raise ValueError("good_seeds and bad_seeds overlap.")
    if args.target_samples <= 0:
        raise ValueError("--target_samples must be > 0")

    good_files = [seed_file_for(args.candidates_root, args.out_prefix, s) for s in good_seeds]
    bad_files = [seed_file_for(args.candidates_root, args.out_prefix, s) for s in bad_seeds]
    ref_file = seed_file_for(args.candidates_root, args.out_prefix, int(args.reference_seed))

    prompt_info: dict[str, PromptInfo] = {}
    good_freq: Counter[str] = Counter()
    bad_freq: Counter[str] = Counter()
    all_keys: set[str] = set()

    def consume_file(path: Path, is_good: bool) -> None:
        rows = load_jsonl(path)
        per_file_keys: set[str] = set()
        for row in rows:
            key = prompt_key(row["text"])
            per_file_keys.add(key)
            all_keys.add(key)
            if key not in prompt_info:
                prompt_info[key] = PromptInfo(
                    text=row["text"],
                    length=int(row["length"]),
                    source_index=int(row["source_index"]),
                    source_file=str(path),
                )
        if is_good:
            good_freq.update(per_file_keys)
        else:
            bad_freq.update(per_file_keys)

    for p in good_files:
        consume_file(p, is_good=True)
    for p in bad_files:
        consume_file(p, is_good=False)

    ref_rows_raw = load_jsonl(ref_file)
    ref_lengths = [int(x["length"]) for x in ref_rows_raw]
    boundaries = quantile_values(ref_lengths, args.quantile_bins)
    num_bins = len(boundaries) + 1
    ref_bin_counts = [0 for _ in range(num_bins)]
    for l in ref_lengths:
        ref_bin_counts[length_bin(l, boundaries)] += 1
    target_bin_counts = scaled_bin_targets(ref_bin_counts, args.target_samples)

    scored: list[PromptScore] = []
    gden = float(len(good_seeds))
    bden = float(len(bad_seeds))
    for key in all_keys:
        gc = int(good_freq.get(key, 0))
        bc = int(bad_freq.get(key, 0))
        s = (gc / gden) - (bc / bden)
        b = length_bin(prompt_info[key].length, boundaries)
        scored.append(PromptScore(key=key, score=s, good_count=gc, bad_count=bc, bin_idx=b))

    scored.sort(key=lambda x: (-x.score, x.key))

    # elitevote
    by_bin: list[list[PromptScore]] = [[] for _ in range(num_bins)]
    for ps in scored:
        by_bin[ps.bin_idx].append(ps)

    selected_vote_keys: list[str] = []
    selected_vote_set: set[str] = set()
    for b in range(num_bins):
        take = min(target_bin_counts[b], len(by_bin[b]))
        for ps in by_bin[b][:take]:
            selected_vote_keys.append(ps.key)
            selected_vote_set.add(ps.key)

    if len(selected_vote_keys) < args.target_samples:
        for ps in scored:
            if ps.key in selected_vote_set:
                continue
            selected_vote_keys.append(ps.key)
            selected_vote_set.add(ps.key)
            if len(selected_vote_keys) >= args.target_samples:
                break

    if len(selected_vote_keys) < args.target_samples:
        raise RuntimeError(
            f"Not enough unique prompts for target_samples={args.target_samples}. "
            f"available={len(selected_vote_keys)}"
        )
    selected_vote_keys = selected_vote_keys[: args.target_samples]

    vote_rows = [prompt_info[k] for k in selected_vote_keys]
    rnd = random.Random(int(args.shuffle_seed))
    rnd.shuffle(vote_rows)

    # elitepatch
    base_rows = [PromptInfo(text=x["text"], length=int(x["length"]), source_index=int(x["source_index"]), source_file=str(ref_file)) for x in ref_rows_raw]
    if len(base_rows) < args.target_samples:
        raise RuntimeError(
            f"reference rows ({len(base_rows)}) < target_samples ({args.target_samples})"
        )
    base_rows = base_rows[: args.target_samples]

    score_map = {x.key: x.score for x in scored}
    base_items = []
    for i, row in enumerate(base_rows):
        k = prompt_key(row.text)
        s = float(score_map.get(k, -1.0))
        base_items.append((s, k, i))
    base_items.sort(key=lambda x: (x[0], x[1], x[2]))
    replace_n = max(1, int(round(len(base_rows) * 0.05)))
    replace_idx = [idx for _, _, idx in base_items[:replace_n]]
    replace_idx_set = set(replace_idx)

    kept_rows: list[PromptInfo] = []
    kept_keys: set[str] = set()
    for i, row in enumerate(base_rows):
        if i in replace_idx_set:
            continue
        kept_rows.append(row)
        kept_keys.add(prompt_key(row.text))

    score_sorted_keys = [x.key for x in scored]
    reserve_by_bin: list[list[str]] = [[] for _ in range(num_bins)]
    reserve_global: list[str] = []
    for k in score_sorted_keys:
        if k in kept_keys:
            continue
        reserve_global.append(k)
        reserve_by_bin[length_bin(prompt_info[k].length, boundaries)].append(k)

    used_keys = set(kept_keys)
    patch_rows = list(base_rows)
    bin_fallbacks = 0

    for idx in sorted(replace_idx):
        old_bin = length_bin(base_rows[idx].length, boundaries)
        new_key: str | None = None
        while reserve_by_bin[old_bin]:
            cand = reserve_by_bin[old_bin].pop(0)
            if cand in used_keys:
                continue
            new_key = cand
            break
        if new_key is None:
            while reserve_global:
                cand = reserve_global.pop(0)
                if cand in used_keys:
                    continue
                new_key = cand
                bin_fallbacks += 1
                break
        if new_key is None:
            raise RuntimeError("Failed to find replacement prompt for elitepatch.")
        used_keys.add(new_key)
        patch_rows[idx] = prompt_info[new_key]

    vote_out = args.candidates_root / f"{args.out_prefix}_elitevote_{args.version_tag}.jsonl"
    patch_out = args.candidates_root / f"{args.out_prefix}_elitepatch_{args.version_tag}.jsonl"

    def score_summary(keys: list[str]) -> dict[str, float]:
        # Reference-only prompts may not appear in prompt_info/score_map.
        # Treat unseen prompts consistently with the replacement ranking path.
        vals = [float(score_map.get(k, -1.0)) for k in keys]
        vals = sorted(vals)
        return {
            "min": float(vals[0]),
            "p50": float(vals[len(vals) // 2]),
            "p90": float(vals[min(len(vals) - 1, int((len(vals) - 1) * 0.9))]),
            "max": float(vals[-1]),
            "mean": float(sum(vals) / len(vals)),
        }

    write_jsonl_with_meta(
        out_path=vote_out,
        rows=vote_rows,
        meta={
            "method": "elitevote",
            "version_tag": args.version_tag,
            "out_prefix": args.out_prefix,
            "good_seeds": good_seeds,
            "bad_seeds": bad_seeds,
            "reference_seed": args.reference_seed,
            "reference_file": str(ref_file),
            "target_samples": args.target_samples,
            "quantile_bins": int(args.quantile_bins),
            "boundaries": boundaries,
            "ref_bin_counts": ref_bin_counts,
            "target_bin_counts": target_bin_counts,
            "score_formula": "good_freq/|G| - bad_freq/|B|",
            "shuffle_seed": int(args.shuffle_seed),
            "score_summary": score_summary(selected_vote_keys),
            "sources": {
                "good_files": [str(x) for x in good_files],
                "bad_files": [str(x) for x in bad_files],
            },
        },
    )

    patch_keys = [prompt_key(r.text) for r in patch_rows]
    write_jsonl_with_meta(
        out_path=patch_out,
        rows=patch_rows,
        meta={
            "method": "elitepatch",
            "version_tag": args.version_tag,
            "out_prefix": args.out_prefix,
            "good_seeds": good_seeds,
            "bad_seeds": bad_seeds,
            "reference_seed": args.reference_seed,
            "reference_file": str(ref_file),
            "target_samples": args.target_samples,
            "quantile_bins": int(args.quantile_bins),
            "boundaries": boundaries,
            "ref_bin_counts": ref_bin_counts,
            "replace_ratio": 0.05,
            "replace_count": replace_n,
            "bin_fallback_count": bin_fallbacks,
            "score_formula": "good_freq/|G| - bad_freq/|B|",
            "score_summary": score_summary(patch_keys),
            "sources": {
                "good_files": [str(x) for x in good_files],
                "bad_files": [str(x) for x in bad_files],
                "elitevote_file": str(vote_out),
            },
        },
    )

    print(f"[DONE] elitevote: {vote_out}")
    print(f"[DONE] elitepatch: {patch_out}")


if __name__ == "__main__":
    main()
