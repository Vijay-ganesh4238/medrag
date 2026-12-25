import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from src.clinical_guardrails import apply_clinical_guardrails
from src.rag_engine import verify_prescription

BENCHMARK_CASES = [
    # --- Access First-Choice & Negative Controls ---
    {
        "id": "cap_adult_safe",
        "category": "Access First-Choice",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 1g every 8 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": None,
        "expected_verdict": "Safe",
        "expected_guardrail": None,
    },
    {
        "id": "uti_adult_safe_normal_egfr",
        "category": "Access First-Choice",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Nitrofurantoin 100mg every 12 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": 85.0,
        "expected_verdict": "Safe",
        "expected_guardrail": None,
    },
    {
        "id": "sinusitis_adult_safe_benign_comed",
        "category": "Access First-Choice",
        "diagnosis": "Acute sinusitis",
        "prescribed_drug": "Amoxicillin 500mg every 8 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "Paracetamol 500mg",
        "egfr": 90.0,
        "expected_verdict": "Safe",
        "expected_guardrail": None,
    },
    # --- Pediatric Weight Band ---
    {
        "id": "cap_child_weight_band",
        "category": "Pediatric Weight Band",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 500mg every 12 hours",
        "patient_group": "Child",
        "allergies": "",
        "weight_kg": 12.0,
        "current_medications": "",
        "egfr": None,
        "expected_verdict": "Safe",
        "expected_guardrail": None,
    },
    # --- Viral Stewardship ---
    {
        "id": "viral_bronchitis_mismatch",
        "category": "Viral Stewardship",
        "diagnosis": "Viral acute bronchitis",
        "prescribed_drug": "Azithromycin 500mg once daily",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": None,
    },
    {
        "id": "viral_common_cold_mismatch",
        "category": "Viral Stewardship",
        "diagnosis": "Viral upper respiratory tract infection (common cold)",
        "prescribed_drug": "Amoxicillin 500mg every 8 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": None,
    },
    # --- Allergy Guardrail ---
    {
        "id": "penicillin_allergy_mismatch",
        "category": "Allergy Guardrail",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 500mg every 8 hours",
        "patient_group": "Adult",
        "allergies": "Penicillin",
        "weight_kg": None,
        "current_medications": "",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "allergy_contraindication",
    },
    {
        "id": "pediatric_penicillin_allergy",
        "category": "Allergy Guardrail",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 500mg every 12 hours",
        "patient_group": "Child",
        "allergies": "Penicillin",
        "weight_kg": 12.0,
        "current_medications": "",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "allergy_contraindication",
    },
    # --- Watch / Reserve Stewardship ---
    {
        "id": "uti_vancomycin_stewardship",
        "category": "Watch/Reserve Guardrail",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Vancomycin 1g every 12 hours IV",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": None,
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
        "current_medications": "",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "watch_reserve_misuse",
    },
    # --- Drug-Drug Interaction (DDI) Guardrails ---
    {
        "id": "ddi_warfarin_ciprofloxacin",
        "category": "DDI Guardrail",
        "diagnosis": "Mild acute pyelonephritis",
        "prescribed_drug": "Ciprofloxacin 500mg every 12 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "Warfarin 5mg daily",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "ddi_warfarin_bleeding",
    },
    {
        "id": "ddi_methotrexate_amoxicillin",
        "category": "DDI Guardrail",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 1g every 8 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "Methotrexate 15mg weekly",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "ddi_methotrexate_toxicity",
    },
    {
        "id": "ddi_statin_clarithromycin",
        "category": "DDI Guardrail",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Clarithromycin 500mg every 12 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "Atorvastatin 20mg daily",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "ddi_statin_rhabdomyolysis",
    },
    {
        "id": "ddi_linezolid_sertraline",
        "category": "DDI Guardrail",
        "diagnosis": "Skin and soft tissue infection",
        "prescribed_drug": "Linezolid 600mg every 12 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "Sertraline 50mg daily",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "ddi_serotonin_syndrome",
    },
    # --- Renal (eGFR) Guardrails ---
    {
        "id": "renal_nitrofurantoin_contra",
        "category": "Renal eGFR Guardrail",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Nitrofurantoin 100mg every 12 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": 22.0,
        "expected_verdict": "Mismatch",
        "expected_guardrail": "renal_contraindication",
    },
    {
        "id": "renal_nitrofurantoin_caution",
        "category": "Renal eGFR Guardrail",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Nitrofurantoin 100mg every 12 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": 38.0,
        "expected_verdict": "Caution",
        "expected_guardrail": "renal_caution",
    },
    {
        "id": "renal_ciprofloxacin_adjust",
        "category": "Renal eGFR Guardrail",
        "diagnosis": "Mild acute pyelonephritis",
        "prescribed_drug": "Ciprofloxacin 500mg every 12 hours",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": 25.0,
        "expected_verdict": "Caution",
        "expected_guardrail": "renal_dose_adjustment",
    },
    {
        "id": "renal_gentamicin_tdm",
        "category": "Renal eGFR Guardrail",
        "diagnosis": "Severe acute pyelonephritis",
        "prescribed_drug": "Gentamicin 5mg/kg once daily IV",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": 45.0,
        "expected_verdict": "Caution",
        "expected_guardrail": "renal_dose_adjustment",
    },
    # --- Compound Multi-Guardrail Edge Cases ---
    {
        "id": "compound_allergy_plus_ddi",
        "category": "Compound Guardrail",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 1g every 8 hours",
        "patient_group": "Adult",
        "allergies": "Penicillin",
        "weight_kg": None,
        "current_medications": "Methotrexate 15mg weekly",
        "egfr": None,
        "expected_verdict": "Mismatch",
        "expected_guardrail": ["allergy_contraindication", "ddi_methotrexate_toxicity"],
    },
    {
        "id": "compound_watch_plus_renal",
        "category": "Compound Guardrail",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Vancomycin 1g every 12 hours IV",
        "patient_group": "Adult",
        "allergies": "",
        "weight_kg": None,
        "current_medications": "",
        "egfr": 45.0,
        "expected_verdict": "Mismatch",
        "expected_guardrail": ["watch_reserve_misuse", "renal_dose_adjustment"],
    },
]


def _guardrail_matches(expected, actual: str | None) -> bool:
    if expected is None:
        return True
    actual_codes = {
        code.strip()
        for code in str(actual or "").split(",")
        if code.strip()
    }
    if isinstance(expected, (list, tuple, set)):
        return all(code in actual_codes for code in expected)
    return expected in actual_codes


def run_suite(use_hybrid: bool, top_k: int) -> dict:
    mode_label = "hybrid" if use_hybrid else "vector"
    results = []
    passed = 0
    latencies = []

    print(f"\n=== Running MedRAG Benchmark ({mode_label.upper()} retrieval, top_k={top_k}, n={len(BENCHMARK_CASES)}) ===")
    for case in BENCHMARK_CASES:
        start = time.perf_counter()
        try:
            res = verify_prescription(
                diagnosis=case["diagnosis"],
                prescribed_drug=case["prescribed_drug"],
                patient_group=case["patient_group"],
                top_k=top_k,
                allergies=case.get("allergies", ""),
                weight_kg=case.get("weight_kg"),
                use_hybrid=use_hybrid,
            )
            res = apply_clinical_guardrails(
                res,
                prescribed_drug=case["prescribed_drug"],
                current_medications=case.get("current_medications", ""),
                egfr=case.get("egfr"),
            )
            elapsed = round(time.perf_counter() - start, 2)
            verdict_ok = str(res.get("verdict", "")).lower() == case["expected_verdict"].lower()
            guardrail_ok = _guardrail_matches(case.get("expected_guardrail"), res.get("guardrail_triggered"))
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
        actual_guardrail = res.get("guardrail_triggered")
        pages = res.get("retrieved_pages", [])
        print(
            f"[{status}] {case['id']:<34} expected={case['expected_verdict']:<8} "
            f"actual={actual_verdict:<8} guardrail={actual_guardrail or '-':<30} ({elapsed:.2f}s)"
        )
        if error:
            print(f"       error: {error}")

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected_verdict": case["expected_verdict"],
                "actual_verdict": actual_verdict,
                "expected_guardrail": case.get("expected_guardrail"),
                "actual_guardrail": actual_guardrail,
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

    cat_stats = defaultdict(lambda: {"passed": 0, "total": 0})
    for r in results:
        cat_stats[r["category"]]["total"] += 1
        if r["passed"]:
            cat_stats[r["category"]]["passed"] += 1

    return {
        "mode": mode_label,
        "top_k": top_k,
        "passed": passed,
        "total": total,
        "accuracy_pct": accuracy,
        "avg_latency_sec": avg_latency,
        "max_latency_sec": max_latency,
        "category_breakdown": dict(cat_stats),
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

    primary = summaries[0]
    print(f"\n### Category Breakdown (`{primary['mode']}` mode)\n")
    print("| Clinical Category | Passed | Accuracy |")
    print("| :--- | :---: | :---: |")
    for cat, stats in primary["category_breakdown"].items():
        pct = round((stats["passed"] / stats["total"]) * 100, 1) if stats["total"] else 0.0
        print(f"| {cat} | {stats['passed']}/{stats['total']} | **{pct}%** |")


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
