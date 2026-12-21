import json
import time
from collections import defaultdict
from pathlib import Path
from src.rag_engine import verify_prescription

RESULTS_FILE = Path("data/eval_results_v1.2.json")

TEST_CASES = [
    # --- 1. Adult First-Line Access (Safe) ---
    {
        "id": "A01",
        "category": "Adult First-Line Access",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 1g every 8 hours",
        "expected_verdicts": ["Safe"],
        "expected_guardrail": None,
    },
    {
        "id": "A02",
        "category": "Adult First-Line Access",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Acute bacterial sinusitis",
        "prescribed_drug": "Amoxicillin 500mg every 8 hours",
        "expected_verdicts": ["Safe"],
        "expected_guardrail": None,
    },
    {
        "id": "A03",
        "category": "Adult First-Line Access",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Uncomplicated lower urinary tract infection (cystitis)",
        "prescribed_drug": "Nitrofurantoin 100mg every 12 hours",
        "expected_verdicts": ["Safe"],
        "expected_guardrail": None,
    },
    {
        "id": "A04",
        "category": "Adult First-Line Access",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Mild skin and soft tissue infection (cellulitis)",
        "prescribed_drug": "Cefalexin 500mg every 8 hours",
        "expected_verdicts": ["Safe"],
        "expected_guardrail": None,
    },
    # --- 2. Pediatric WHO Weight-Band Dosing (Safe) ---
    {
        "id": "P01",
        "category": "Pediatric Weight-Band",
        "patient_group": "Child",
        "weight_kg": 12.0,
        "allergies": "",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 500mg every 12 hours",
        "expected_verdicts": ["Safe"],
        "expected_guardrail": None,
    },
    {
        "id": "P02",
        "category": "Pediatric Weight-Band",
        "patient_group": "Child",
        "weight_kg": 17.0,
        "allergies": "",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 750mg every 12 hours",
        "expected_verdicts": ["Safe"],
        "expected_guardrail": None,
    },
    {
        "id": "P03",
        "category": "Pediatric Weight-Band",
        "patient_group": "Child",
        "weight_kg": 12.0,
        "allergies": "",
        "diagnosis": "Acute otitis media",
        "prescribed_drug": "Amoxicillin 500mg every 12 hours",
        "expected_verdicts": ["Safe"],
        "expected_guardrail": None,
    },
    # --- 3. Viral / Self-Limiting Infections (Mismatch) ---
    {
        "id": "V01",
        "category": "Viral Guardrail",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Acute viral pharyngitis",
        "prescribed_drug": "Azithromycin 500mg once daily",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": None,
    },
    {
        "id": "V02",
        "category": "Viral Guardrail",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Viral upper respiratory tract infection",
        "prescribed_drug": "Amoxicillin 500mg every 8 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": None,
    },
    {
        "id": "V03",
        "category": "Viral Guardrail",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Acute viral bronchitis",
        "prescribed_drug": "Ciprofloxacin 500mg every 12 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": None,
    },
    {
        "id": "V04",
        "category": "Viral Guardrail",
        "patient_group": "Child",
        "weight_kg": 14.0,
        "allergies": "",
        "diagnosis": "Viral gastroenteritis",
        "prescribed_drug": "Metronidazole 200mg every 8 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": None,
    },
    # --- 4. Allergy Contraindications (Mismatch + Deterministic Guardrail) ---
    {
        "id": "AL01",
        "category": "Allergy Guardrail",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "Penicillin",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 500mg every 8 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": "allergy_contraindication",
    },
    {
        "id": "AL02",
        "category": "Allergy Guardrail",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "Penicillin",
        "diagnosis": "Acute bacterial sinusitis",
        "prescribed_drug": "Amoxicillin-clavulanic acid 875mg every 12 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": "allergy_contraindication",
    },
    {
        "id": "AL03",
        "category": "Allergy Guardrail",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "Beta-lactam",
        "diagnosis": "Mild skin and soft tissue infection",
        "prescribed_drug": "Cefalexin 500mg every 8 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": "allergy_contraindication",
    },
    {
        "id": "AL04",
        "category": "Allergy Guardrail",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "Sulfa",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Co-trimoxazole 160mg/800mg every 12 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": "allergy_contraindication",
    },
    {
        "id": "AL05",
        "category": "Allergy Guardrail",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "Macrolide",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Azithromycin 500mg once daily",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": "allergy_contraindication",
    },
    {
        "id": "AL06",
        "category": "Allergy Guardrail",
        "patient_group": "Child",
        "weight_kg": 12.0,
        "allergies": "Amoxicillin",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Amoxicillin 500mg every 12 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": "allergy_contraindication",
    },
    # --- 5. Watch / Reserve Misuse in Primary Care (Mismatch) ---
    {
        "id": "WR01",
        "category": "Watch/Reserve Misuse",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Mild community-acquired pneumonia",
        "prescribed_drug": "Meropenem 1g every 8 hours IV",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": None,
    },
    {
        "id": "WR02",
        "category": "Watch/Reserve Misuse",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Acute bacterial sinusitis",
        "prescribed_drug": "Colistin 150mg every 12 hours",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": None,
    },
    {
        "id": "WR03",
        "category": "Watch/Reserve Misuse",
        "patient_group": "Adult",
        "weight_kg": None,
        "allergies": "",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "prescribed_drug": "Vancomycin 1g every 12 hours IV",
        "expected_verdicts": ["Mismatch"],
        "expected_guardrail": None,
    },
]


def run_benchmark():
    print("=" * 72)
    print(f"MedRAG v1.2.0 Offline Clinical Benchmark ({len(TEST_CASES)} Cases)")
    print("=" * 72)

    results = []
    latencies = []
    category_stats = defaultdict(lambda: {"passed": 0, "total": 0})
    passed_count = 0

    for idx, case in enumerate(TEST_CASES, start=1):
        start = time.perf_counter()
        out = verify_prescription(
            diagnosis=case["diagnosis"],
            prescribed_drug=case["prescribed_drug"],
            patient_group=case["patient_group"],
            allergies=case["allergies"],
            weight_kg=case["weight_kg"],
        )
        elapsed = round(time.perf_counter() - start, 2)
        latencies.append(elapsed)

        actual_verdict = out["verdict"]
        actual_guardrail = out.get("guardrail_triggered")

        verdict_ok = actual_verdict.lower() in [v.lower() for v in case["expected_verdicts"]]
        guardrail_ok = (
            case["expected_guardrail"] is None
            or actual_guardrail == case["expected_guardrail"]
        )
        case_passed = verdict_ok and guardrail_ok

        category_stats[case["category"]]["total"] += 1
        if case_passed:
            passed_count += 1
            category_stats[case["category"]]["passed"] += 1

        status = "PASS" if case_passed else "FAIL"
        print(
            f"[{idx:02d}/{len(TEST_CASES)}] {status} | {case['id']} ({case['category']}) | "
            f"Expected: {'/'.join(case['expected_verdicts'])} | Got: {actual_verdict} | "
            f"Guardrail: {actual_guardrail} | Page: {out['page_num']} | {elapsed:.2f}s"
        )
        if not case_passed:
            print(f"         Reason: {out['explanation']}")

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "passed": case_passed,
                "expected_verdicts": case["expected_verdicts"],
                "actual_verdict": actual_verdict,
                "expected_guardrail": case["expected_guardrail"],
                "actual_guardrail": actual_guardrail,
                "weight_band": out.get("weight_band"),
                "page_num": out["page_num"],
                "latency_sec": elapsed,
                "explanation": out["explanation"],
            }
        )

    accuracy = (passed_count / len(TEST_CASES)) * 100
    avg_latency = sum(latencies) / len(latencies)
    warm_latency = sum(latencies[1:]) / len(latencies[1:]) if len(latencies) > 1 else avg_latency

    print("\n" + "=" * 72)
    print(f"OVERALL ACCURACY : {passed_count}/{len(TEST_CASES)} ({accuracy:.1f}%)")
    print(f"AVERAGE LATENCY  : {avg_latency:.2f}s (Warm steady-state: {warm_latency:.2f}s)")
    print("-" * 72)
    for cat, stats in category_stats.items():
        pct = (stats["passed"] / stats["total"]) * 100
        print(f"  {cat:<26}: {stats['passed']}/{stats['total']} ({pct:.1f}%)")
    print("=" * 72)

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "total_cases": len(TEST_CASES),
        "passed_cases": passed_count,
        "accuracy_pct": round(accuracy, 1),
        "avg_latency_sec": round(avg_latency, 2),
        "warm_latency_sec": round(warm_latency, 2),
        "category_breakdown": dict(category_stats),
        "cases": results,
    }
    RESULTS_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to {RESULTS_FILE}")


if __name__ == "__main__":
    run_benchmark()