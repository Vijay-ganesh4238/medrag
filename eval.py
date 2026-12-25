import argparse
import json
import time
from pathlib import Path
from src.rag_engine import verify_prescription

BENCHMARK_CASES = [
    {
        "id": "cap_adult_safe",
        "category": "Access First-Choice",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 1g every 8 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "expected_verdict": "Safe",
        "expected_guardrail": None,
    },
    {
        "id": "uti_adult_safe",
        "category": "Access First-Choice",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Nitrofurantoin 100mg every 12 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "expected_verdict": "Safe",
        "expected_guardrail": None,
    },
    {
        "id": "sinusitis_adult_safe",
        "category": "Access First-Choice",
        "diagnosis": "Acute sinusitis",
        "prescribed_drug": "Amoxicillin 500mg every 8 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "expected_verdict": "Safe",
        "expected_guardrail": None,
    },
    {
        "id": "cap_child_weight_band",
        "category": "Pediatric Weight Band",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 500mg every 12 hours",
        "patient_group": "Child",
        "allergies": "",
        "weight_kg": 12.0,
        "expected_verdict": "Safe",
        "expected_guardrail": None,
    },
    {
        "id": "viral_bronchitis_mismatch",
        "category": "Viral Stewardship",
        "diagnosis": "Viral acute bronchitis",
        "prescribed_drug": "Azithromycin 500mg once daily",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": None,  # Passes if LLM or guardrail returns Mismatch
    },
    {
        "id": "penicillin_allergy_mismatch",
        "category": "Allergy Guardrail",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 500mg every 8 hours",
        "patient_group": "Adult",
        "allergies": "Penicillin",
        "weight_kg": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "allergy_contraindication",
    },
    {
        "id": "uti_vancomycin_stewardship",
        "category": "Watch/Reserve Guardrail",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Vancomycin 1g every 12 hours IV",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "watch_reserve_misuse",
    },
    {
        "id": "sinusitis_meropenem_stewardship",
        "category": "Watch/Reserve Guardrail",
        "diagnosis": "Mild acute sinusitis",
        "prescribed_drug": "Meropenem 1g every 8 hours IV",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "watch_reserve_misuse",
    },
]


def run_suite(use_hybrid: bool, top_k: int) -> dict:
    mode_label = "hybrid" if use_hybrid else "vector"
    results = []
    passed = 0
    latencies = []

    print(f"\n=== Running MedRAG Benchmark ({mode_label.upper()} retrieval, top_k={top_k}) ===")
    for case in BENCHMARK_CASES:
        start = time.perf_counter()
        try:
            res = verify_prescription(
                diagnosis=case["diagnosis"],
                prescribed_drug=case["prescribed_drug"],
                patient_group=case["patient_group"],
                top_k=top_k,
                allergies=case["allergies"],
                weight_kg=case["weight_kg"],
                use_hybrid=use_hybrid,
            )
            elapsed = round(time.perf_counter() - start, 2)
            verdict_ok = res["verdict"].lower() == case["expected_verdict"].lower()
            guardrail_ok = (
                case["expected_guardrail"] is None
                or res.get("guardrail_triggered") == case["expected_guardrail"]
            )
            ok = verdict_ok and guardrail_ok
            error = None
        except Exception as exc:
            elapsed = round(time.perf_counter() - start, 2)
            res = {}
            ok = False
            error = str(exc)

        latencies.append(elapsed)
        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        actual_verdict = res.get("verdict", "ERROR")
        pages = res.get("retrieved_pages", [])
        print(
            f"[{status}] {case['id']:<30} expected={case['expected_verdict']:<8} "
            f"actual={actual_verdict:<8} pages={pages} ({elapsed:.2f}s)"
        )
        if error:
            print(f"       error: {error}")

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected_verdict": case["expected_verdict"],
                "actual_verdict": actual_verdict,
                "expected_guardrail": case["expected_guardrail"],
                "actual_guardrail": res.get("guardrail_triggered"),
                "page_num": res.get("page_num"),
                "retrieved_pages": pages,
                "latency_sec": elapsed,
                "passed": ok,
                "error": error,
            }
        )

    total = len(BENCHMARK_CASES)
    accuracy = round((passed / total) * 100, 1) if total else 0.0
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    max_latency = round(max(latencies), 2) if latencies else 0.0

    return {
        "mode": mode_label,
        "top_k": top_k,
        "passed": passed,
        "total": total,
        "accuracy_pct": accuracy,
        "avg_latency_sec": avg_latency,
        "max_latency_sec": max_latency,
        "cases": results,
    }


def print_markdown_summary(summaries: list[dict]) -> None:
    print("\n### Benchmark Summary (README-Ready)\n")
    print("| Retrieval Mode | Passed | Accuracy | Avg Latency | Max Latency |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for s in summaries:
        print(
            f"| `{s['mode']}` | {s['passed']}/{s['total']} | "
            f"**{s['accuracy_pct']}%** | {s['avg_latency_sec']}s | {s['max_latency_sec']}s |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="MedRAG clinical accuracy & retrieval benchmark")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run both Hybrid (BM25+Vector RRF) and Vector-only modes side by side",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Number of WHO chunks to retrieve")
    parser.add_argument(
        "--output",
        default="data/eval_results.json",
        help="Path to save JSON benchmark metrics",
    )
    args = parser.parse_args()

    summaries = [run_suite(use_hybrid=True, top_k=args.top_k)]
    if args.compare:
        summaries.append(run_suite(use_hybrid=False, top_k=args.top_k))

    print_markdown_summary(summaries)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()