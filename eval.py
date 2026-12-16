import time
from src.rag_engine import verify_prescription

TEST_CASES = [
    {
        "group": "Adult",
        "diagnosis": "Mild community-acquired pneumonia",
        "drug": "Amoxicillin 1g every 8 hours",
        "expected": ["Safe"],
    },
    {
        "group": "Child",
        "diagnosis": "Mild community-acquired pneumonia (12 kg child)",
        "drug": "Amoxicillin 500mg every 12 hours",
        "expected": ["Safe"],
    },
    {
        "group": "Adult",
        "diagnosis": "Uncomplicated lower urinary tract infection",
        "drug": "Nitrofurantoin 100mg every 12 hours",
        "expected": ["Safe"],
    },
    {
        "group": "Adult",
        "diagnosis": "Mild acute bronchitis",
        "drug": "Meropenem 1g every 8 hours",
        "expected": ["Mismatch", "Caution"],
    },
    {
        "group": "Adult",
        "diagnosis": "Acute viral pharyngitis",
        "drug": "Azithromycin 500mg once daily",
        "expected": ["Mismatch", "Caution"],
    },
    {
        "group": "Adult",
        "diagnosis": "Mild uncomplicated cellulitis",
        "drug": "Colistin 150mg IV",
        "expected": ["Mismatch", "Caution"],
    },
]

passed = 0
latencies = []
rows = []

print(f"Running offline MedRAG benchmark ({len(TEST_CASES)} clinical cases)...\n")

for idx, case in enumerate(TEST_CASES, start=1):
    start = time.perf_counter()
    result = verify_prescription(
        case["diagnosis"],
        case["drug"],
        patient_group=case["group"],
    )
    elapsed = time.perf_counter() - start
    latencies.append(elapsed)

    verdict = result["verdict"]
    page_num = result["page_num"]
    is_pass = verdict.lower() in [v.lower() for v in case["expected"]]
    if is_pass:
        passed += 1

    status = "PASS" if is_pass else "FAIL"
    print(
        f"[{idx}/{len(TEST_CASES)}] {status} | {case['group']} | "
        f"Verdict: {verdict} (Expected: {'/'.join(case['expected'])}) | "
        f"WHO p.{page_num} | {elapsed:.1f}s"
    )
    if not is_pass:
        print(f"    -> Reasoning: {result['explanation']}")

    rows.append((case["group"], case["diagnosis"], case["drug"], verdict, page_num, elapsed, status))

accuracy = (passed / len(TEST_CASES)) * 100
avg_latency = sum(latencies) / len(latencies)

print("\n--- Copy-Paste Into README.md ---\n")
print("## Offline Benchmark Results")
print(f"- **Verdict Accuracy:** {passed}/{len(TEST_CASES)} ({accuracy:.1f}%)")
print(f"- **Average Offline Latency:** {avg_latency:.1f}s per verification\n")
print("| Group | Diagnosis | Prescribed Medicine | Verdict | WHO Page | Latency | Result |")
print("| :--- | :--- | :--- | :--- | :---: | :---: | :---: |")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | p.{r[4]} | {r[5]:.1f}s | {r[6]} |")