"""Evaluate the CORDIS agent against reference SPARQL answers.

  python eval/run_eval.py                 # all questions, default model
  python eval/run_eval.py --only q04 q10  # subset
  python eval/run_eval.py --refs-only     # just check the reference queries run
Writes eval/results/<model>-<timestamp>.json and prints a summary table.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cordis_agent.agent import DEFAULT_MODEL, Deps, ask  # noqa: E402
from cordis_agent.endpoint import QueryResult, SparqlClient, SparqlError  # noqa: E402

HERE = Path(__file__).parent


def norm(v: str) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower()


def numbers(rows) -> list[float]:
    out = []
    for r in rows:
        for c in r:
            try:
                out.append(float(str(c).replace(",", "")))
            except ValueError:
                pass
    return out


def compare(item: dict, ref: QueryResult, got_rows: list[list[str]]) -> tuple[bool, str]:
    if item["check"] == "scalar":
        target = float(ref.rows[0][0])
        nums = numbers(got_rows)
        ok = any(abs(n - target) <= max(0.01 * abs(target), 0.5) for n in nums)
        return ok, f"expected {target:g}, agent numbers {nums[:5]}"
    col = ref.columns.index(item["key"])
    expected = [norm(r[col]) for r in ref.rows]
    if item["check"] == "ranking":
        expected = expected[:5]
    cells = {norm(c) for r in got_rows for c in r}
    hit = [e for e in expected if e in cells]
    recall = len(hit) / len(expected) if expected else 1.0
    return recall >= 0.8, f"recall {recall:.2f} ({len(hit)}/{len(expected)})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--refs-only", action="store_true")
    a = ap.parse_args()

    items = yaml.safe_load((HERE / "questions.yaml").read_text())
    if a.only:
        items = [i for i in items if i["id"] in a.only]
    client = SparqlClient(default_limit=10000)
    results = []
    for it in items:
        try:
            ref = client.select(it["sparql"])
        except SparqlError as e:  # a broken reference must not stop the run
            print(f"REF-ERROR {it['id']}: {e}"[:300], flush=True)
            results.append({"id": it["id"], "level": it["level"], "question": it["question"], "ok": False,
                            "detail": f"reference query failed: {e}"[:300], "seconds": 0})
            continue
        if a.refs_only:
            print(f"{it['id']} ref {len(ref.rows)} rows {ref.seconds:.1f}s {ref.rows[:2]}")
            continue
        rec = {"id": it["id"], "level": it["level"], "question": it["question"]}
        t0 = time.monotonic()
        deps = Deps()
        try:
            ans, deps, run = ask(it["question"], model=a.model, deps=deps)
            # Re-execute the agent's final query so we judge real data, not what the model copied.
            try:
                got = SparqlClient(default_limit=1000).select(ans.sparql).rows
            except SparqlError as e:
                got, rec["final_query_error"] = ans.rows, str(e)
            ok, detail = compare(it, ref, got)
            rec |= {"ok": ok, "detail": detail, "answer": ans.answer, "sparql": ans.sparql,
                    "queries": deps.queries_run, "errors": sum("error" in e for e in deps.sparql.log),
                    "tokens_in": run.usage.input_tokens, "tokens_out": run.usage.output_tokens}
        except Exception as e:  # count crashes as failures, keep going
            rec |= {"ok": False, "detail": f"{type(e).__name__}: {e}"[:300], "query_log": deps.sparql.log}
        rec["seconds"] = round(time.monotonic() - t0, 1)
        results.append(rec)
        print(f"{'PASS' if rec['ok'] else 'FAIL'} {it['id']} L{it['level']} {rec['seconds']:5.1f}s "
              f"q={rec.get('queries', '-')} err={rec.get('errors', '-')} | {rec['detail']}", flush=True)

    if a.refs_only or not results:
        return
    n = len(results)
    print(f"\n{a.model}: {sum(r['ok'] for r in results)}/{n} correct")
    for lvl in sorted({r["level"] for r in results}):
        rs = [r for r in results if r["level"] == lvl]
        print(f"  level {lvl}: {sum(r['ok'] for r in rs)}/{len(rs)}")
    out = HERE / "results" / f"{a.model.replace(':', '_')}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
