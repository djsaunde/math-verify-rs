"""Large-scale differential audit comparing math-verify-rs vs. huggingface/Math-Verify
on real public math benchmarks (HuggingFaceH4/MATH-500 + KbsdJames/Omni-MATH).

Usage:
    python benches/differential_audit.py \
        --cache /tmp/math_audit_cache.jsonl \
        --upstream-python /path/to/math-verify/.venv/bin/python
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Any


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    while offset < max_rows:
        length = min(page_size, max_rows - offset)
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "math-verify-rs-audit/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode())
        batch = data.get("rows", [])
        if not batch:
            break
        for r in batch:
            row = r["row"]
            rows.append(
                {
                    "dataset": dataset,
                    "answer": str(row.get("answer", "")),
                    "solution": str(row.get("solution", "")),
                }
            )
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def load_or_fetch_pairs(cache_path: pathlib.Path, math500_n: int, omnimath_n: int) -> list[dict[str, Any]]:
    if cache_path.exists():
        rows = [json.loads(line) for line in cache_path.read_text().splitlines() if line.strip()]
    else:
        print(f"Fetching MATH-500 ({math500_n}) + Omni-MATH ({omnimath_n}) from HuggingFace...", file=sys.stderr)
        rows = fetch_hf_rows("HuggingFaceH4/MATH-500", "default", "test", math500_n)
        rows.extend(fetch_hf_rows("KbsdJames/Omni-MATH", "default", "test", omnimath_n))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(f"Cached {len(rows)} real problems to {cache_path}", file=sys.stderr)

    pairs: list[dict[str, Any]] = []
    n = len(rows)
    for i, r in enumerate(rows):
        # Wrap bare gold answer in $...$ if it has no math delimiters (standard evaluation convention)
        ans = r["answer"].strip()
        gold = ans if ("$" in ans or r"\boxed" in ans or r"\(" in ans or r"\[" in ans) else f"${ans}$"
        sol = r["solution"]
        # Positive pair: (gold answer, full LaTeX solution)
        pairs.append({"id": f"{r['dataset']}#{i}:pos", "kind": "pos", "gold": gold, "pred": sol})
        # Negative pair: (gold answer, another problem's full solution)
        other = rows[(i + 7) % n]["solution"]
        pairs.append({"id": f"{r['dataset']}#{i}:neg", "kind": "neg", "gold": gold, "pred": other})
    return pairs


UPSTREAM_RUNNER = r"""
import json, sys, time
from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig

pairs_path = sys.argv[1]
out_path = sys.argv[2]
pairs = [json.loads(l) for l in open(pairs_path) if l.strip()]
cfg = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]

results = []
timeouts = 0
t0 = time.perf_counter()
for p in pairs:
    s0 = time.perf_counter()
    gp = parse(p["gold"], cfg, parsing_timeout=2)
    pp = parse(p["pred"], cfg, parsing_timeout=2)
    ok = bool(verify(gp, pp, timeout_seconds=2))
    dt = (time.perf_counter() - s0) * 1000.0
    if dt >= 1900.0:
        timeouts += 1
    results.append({"id": p["id"], "ok": ok, "ms": dt, "gp": str(gp)[:120], "pp": str(pp)[:120]})
elapsed = time.perf_counter() - t0
json.dump({"elapsed_s": elapsed, "timeouts": timeouts, "results": results}, open(out_path, "w"))
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=pathlib.Path, required=True)
    ap.add_argument("--upstream-python", type=str, required=True)
    ap.add_argument("--math500", type=int, default=500)
    ap.add_argument("--omnimath", type=int, default=1000)
    ap.add_argument("--show-diffs", type=int, default=40)
    args = ap.parse_args()

    pairs = load_or_fetch_pairs(args.cache, args.math500, args.omnimath)
    pairs_tmp = args.cache.with_suffix(".pairs.jsonl")
    up_out = args.cache.with_suffix(".upstream.json")
    pairs_tmp.write_text("\n".join(json.dumps(p) for p in pairs) + "\n")

    # 1. Run math-verify-rs (single-thread + batch)
    from math_verify_rs import (
        ExprExtractionConfig,
        LatexExtractionConfig,
        parse,
        parse_and_verify_batch,
        verify,
    )

    cfg = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    t0 = time.perf_counter()
    rs_results: list[dict[str, Any]] = []
    for p in pairs:
        gp = parse(p["gold"], cfg)
        pp = parse(p["pred"], cfg)
        ok = bool(verify(gp, pp))
        rs_results.append({"id": p["id"], "ok": ok, "gp": str(gp)[:120], "pp": str(pp)[:120]})
    rs_single_s = time.perf_counter() - t0

    tb0 = time.perf_counter()
    rs_batch = parse_and_verify_batch(
        [p["gold"] for p in pairs],
        [p["pred"] for p in pairs],
        extraction_config=cfg,
    )
    rs_batch_s = time.perf_counter() - tb0
    assert [r["ok"] for r in rs_results] == rs_batch, "Batch/single mismatch!"

    # 2. Run upstream huggingface/Math-Verify (cache upstream results across reruns!)
    if not up_out.exists():
        print(f"Running upstream huggingface/Math-Verify on {len(pairs)} real pairs...", file=sys.stderr)
        subprocess.run(
            [args.upstream_python, "-c", UPSTREAM_RUNNER, str(pairs_tmp), str(up_out)],
            check=True,
        )
    up_data = json.loads(up_out.read_text())
    up_results = up_data["results"]
    up_elapsed_s = up_data["elapsed_s"]
    up_timeouts = up_data["timeouts"]

    # 3. Compare
    agree = 0
    rs_true_up_false = []
    rs_false_up_true = []
    for p, rs, up in zip(pairs, rs_results, up_results):
        if rs["ok"] == up["ok"]:
            agree += 1
        elif rs["ok"] and not up["ok"]:
            rs_true_up_false.append((p, rs, up))
        else:
            rs_false_up_true.append((p, rs, up))

    total = len(pairs)
    print(f"=== REAL-DATASET DIFFERENTIAL AUDIT ({total} pairs: MATH-500 + Omni-MATH) ===")
    print(f"Agreement:         {agree}/{total} ({agree/total*100:.2f}%)")
    print(f"  RS=True,  UP=False: {len(rs_true_up_false)} (pos: {sum(1 for p,_,_ in rs_true_up_false if p['kind']=='pos')}, neg: {sum(1 for p,_,_ in rs_true_up_false if p['kind']=='neg')})")
    print(f"  RS=False, UP=True:  {len(rs_false_up_true)} (pos: {sum(1 for p,_,_ in rs_false_up_true if p['kind']=='pos')}, neg: {sum(1 for p,_,_ in rs_false_up_true if p['kind']=='neg')})")
    print(f"Upstream time:     {up_elapsed_s:.2f}s ({total/up_elapsed_s:.1f} pairs/s, timeouts={up_timeouts})")
    print(f"RS single time:    {rs_single_s:.3f}s ({total/rs_single_s:.1f} pairs/s, {up_elapsed_s/rs_single_s:.1f}x faster)")
    print(f"RS batch time:     {rs_batch_s:.3f}s ({total/rs_batch_s:.1f} pairs/s, {up_elapsed_s/rs_batch_s:.1f}x faster)")

    print(f"\n--- Sample RS=False, UP=True (first {args.show_diffs}) ---")
    for p, rs, up in rs_false_up_true[: args.show_diffs]:
        print(f"  [{p['id']}] gold={p['gold'][:80]!r}")
        print(f"    RS: g={rs['gp']} | p={rs['pp']}")
        print(f"    UP: g={up['gp']} | p={up['pp']}")

    print(f"\n--- Sample RS=True, UP=False (first {args.show_diffs}) ---")
    for p, rs, up in rs_true_up_false[: args.show_diffs]:
        print(f"  [{p['id']}] gold={p['gold'][:80]!r}")
        print(f"    RS: g={rs['gp']} | p={rs['pp']}")
        print(f"    UP: g={up['gp']} | p={up['pp']}")


if __name__ == "__main__":
    main()
