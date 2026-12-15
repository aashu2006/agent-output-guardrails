"""Groundedness eval: accuracy / precision / recall of GroundednessChecker on hand-labelled pairs.

Positive class = "ungrounded" (what the guardrail is meant to catch). A check error counts
as a positive prediction, because the engine fails closed (BLOCK) on errors.

    python3 -m benchmarks.groundedness_eval            # real MiniLM + DeBERTa NLI models
    python3 -m benchmarks.groundedness_eval --all      # separate reports for all four splits
    python3 -m benchmarks.groundedness_eval --verbose  # per-item scores
"""

import argparse
import json
from pathlib import Path
from typing import Any

from agent_output_guardrails.checks.groundedness import GroundednessChecker, _split_sentences

DATA_PATH = Path(__file__).resolve().parent / "data" / "groundedness_eval.json"


SPLITS = (DATA_PATH, DATA_PATH.with_name("groundedness_heldout.json"),
          DATA_PATH.with_name("support_eval.json"), DATA_PATH.with_name("support_heldout.json"))


def load_items(path: Path = DATA_PATH) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["items"]


def source_size(source: str) -> str:
    return "short" if len(_split_sentences(source)) <= 2 else "paragraph"


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["gold"] and r["pred"] for r in rows)
    fp = sum(not r["gold"] and r["pred"] for r in rows)
    fn = sum(r["gold"] and not r["pred"] for r in rows)
    tn = sum(not r["gold"] and not r["pred"] for r in rows)
    n = len(rows)
    return {
        "n": n,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def evaluate(checker: GroundednessChecker, items: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for it in items:
        res = checker.check(it["answer"], {"source": it["source"]})
        rows.append({
            "id": it["id"],
            "type": it["type"],
            "domain": it.get("domain"),
            "trick": it.get("trick"),
            "size": source_size(it["source"]),
            "gold": it["label"] == "ungrounded",
            "pred": (not res.passed) or res.error,
            "score": res.score,
            "error": res.error,
        })

    by_type = {}
    for t in ("supported", "contradicted", "unsupported"):
        sub = [r for r in rows if r["type"] == t]
        # per type, "correct" = the prediction matches the gold label
        by_type[t] = {"n": len(sub), "correct": sum(r["pred"] == r["gold"] for r in sub)}

    return {
        "overall": _metrics(rows),
        "by_source_size": {s: _metrics([r for r in rows if r["size"] == s]) for s in ("short", "paragraph")},
        "by_type": by_type,
        "by_domain": {d: _metrics([r for r in rows if r["domain"] == d])
                      for d in sorted({r["domain"] for r in rows if r["domain"]})},
        "errors": sum(r["error"] for r in rows),
        "threshold": checker.t_ground,
        "rows": rows,
    }


def print_report(report: dict[str, Any], verbose: bool = False) -> None:
    o = report["overall"]
    print("\nGROUNDEDNESS EVAL (positive = ungrounded)")
    print(f"items: {o['n']}   t_ground: {report['threshold']}   check errors: {report['errors']}")
    print(f"accuracy {o['accuracy']:.3f}   precision {o['precision']:.3f}   recall {o['recall']:.3f}")
    print("\nconfusion matrix          pred ungrounded   pred grounded")
    print(f"  gold ungrounded         {o['tp']:<17} {o['fn']}")
    print(f"  gold grounded           {o['fp']:<17} {o['tn']}")
    print("\nby type:")
    for t, v in report["by_type"].items():
        print(f"  {t:<13} {v['correct']}/{v['n']} correct")
    print("\nby source size:")
    for s, m in report["by_source_size"].items():
        print(f"  {s:<10} n={m['n']:<3} acc {m['accuracy']:.3f}  prec {m['precision']:.3f}  "
              f"rec {m['recall']:.3f}  (tp {m['tp']} fp {m['fp']} fn {m['fn']} tn {m['tn']})")
    if report["by_domain"]:
        print("\nby domain:")
        for domain, metrics in report["by_domain"].items():
            print(f"  {domain:<10} n={metrics['n']}  false blocks={metrics['fp']}  misses={metrics['fn']}")
    if verbose:
        print("\nid  type          trick     size       score   gold        pred")
        for r in report["rows"]:
            print(f"{r['id']:<3} {r['type']:<13} {r['trick'] or '':<9} {r['size']:<10} "
                  f"{r['score'] if r['score'] is not None else 'err':<7} "
                  f"{'ungrounded' if r['gold'] else 'grounded':<11} "
                  f"{'ungrounded' if r['pred'] else 'grounded'}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Groundedness eval on hand-labelled pairs")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--data", type=Path, default=DATA_PATH)
    data.add_argument("--all", action="store_true", help="Report each dataset separately")
    parser.add_argument("--verbose", action="store_true", help="print per-item scores")
    args = parser.parse_args()
    checker = GroundednessChecker()
    errors = 0
    for path in SPLITS if args.all else (args.data,):
        print(path.name)
        report = evaluate(checker, load_items(path))
        print_report(report, verbose=args.verbose)
        errors += report["errors"]
    if errors:
        raise SystemExit(f"{errors} checker errors. Resolve these before comparing results.")


if __name__ == "__main__":
    main()
