from typing import Any

DDI_RULES = [
    {
        "co_meds": ["warfarin"],
        "antibiotics": [
            "metronidazole",
            "ciprofloxacin",
            "levofloxacin",
            "sulfamethoxazole",
            "trimethoprim",
            "cotrimoxazole",
            "clarithromycin",
            "erythromycin",
            "azithromycin",
        ],
        "severity": "Mismatch",
        "code": "ddi_warfarin_bleeding",
        "message": "MAJOR DDI (Warfarin): Co-prescribing this antibiotic inhibits warfarin clearance and raises INR/major bleeding risk. Choose a lower-risk alternative or adjust warfarin with close INR monitoring.",
    },
    {
        "co_meds": ["methotrexate"],
        "antibiotics": ["trimethoprim", "sulfamethoxazole", "cotrimoxazole", "amoxicillin", "penicillin", "ciprofloxacin"],
        "severity": "Mismatch",
        "code": "ddi_methotrexate_toxicity",
        "message": "MAJOR DDI (Methotrexate): Reduces renal clearance or adds folate antagonism, risking severe bone marrow and hematologic toxicity.",
    },
    {
        "co_meds": ["simvastatin", "lovastatin", "atorvastatin"],
        "antibiotics": ["clarithromycin", "erythromycin"],
        "severity": "Mismatch",
        "code": "ddi_statin_rhabdomyolysis",
        "message": "MAJOR DDI (Statin + Macrolide): Strong CYP3A4 inhibition increases statin levels and rhabdomyolysis risk. Hold statin or switch to Azithromycin.",
    },
    {
        "co_meds": ["sertraline", "fluoxetine", "citalopram", "escitalopram", "venlafaxine", "tramadol", "ssri"],
        "antibiotics": ["linezolid"],
        "severity": "Mismatch",
        "code": "ddi_serotonin_syndrome",
        "message": "MAJOR DDI (Linezolid + Serotonergic Agent): MAO inhibition triggers life-threatening serotonin syndrome.",
    },
]

RENAL_RULES = [
    {
        "antibiotics": ["nitrofurantoin"],
        "max_egfr": 30.0,
        "severity": "Mismatch",
        "code": "renal_contraindication",
        "message": "RENAL CONTRAINDICATION (eGFR < 30 mL/min/1.73m2): Nitrofurantoin achieves inadequate urinary concentration and risks systemic pulmonary/neurologic toxicity.",
    },
    {
        "antibiotics": ["nitrofurantoin"],
        "max_egfr": 45.0,
        "severity": "Caution",
        "code": "renal_caution",
        "message": "RENAL CAUTION (eGFR 30-44 mL/min/1.73m2): Avoid Nitrofurantoin if alternatives exist; restrict strictly to short-course (3-7 day) uncomplicated UTI if necessary.",
    },
    {
        "antibiotics": ["gentamicin", "amikacin", "vancomycin"],
        "max_egfr": 60.0,
        "severity": "Caution",
        "code": "renal_dose_adjustment",
        "message": "RENAL DOSE ADJUSTMENT (eGFR < 60 mL/min/1.73m2): High nephrotoxicity risk. Mandatory renal interval extension and therapeutic drug monitoring (TDM).",
    },
    {
        "antibiotics": ["ciprofloxacin", "levofloxacin", "meropenem", "cefepime", "amoxicillin-clavulanate", "co-amoxiclav"],
        "max_egfr": 30.0,
        "severity": "Caution",
        "code": "renal_dose_adjustment",
        "message": "RENAL DOSE ADJUSTMENT (eGFR < 30 mL/min/1.73m2): Reduced renal clearance requires dose reduction or extended dosing interval.",
    },
]


def apply_clinical_guardrails(
    result: dict[str, Any],
    prescribed_drug: str,
    current_medications: str = "",
    egfr: float | None = None,
) -> dict[str, Any]:
    drug_l = (prescribed_drug or "").lower()
    meds_l = (current_medications or "").lower()

    alerts: list[str] = []
    codes: list[str] = []
    escalated_severity: str | None = None

    if meds_l.strip():
        for rule in DDI_RULES:
            if any(m in meds_l for m in rule["co_meds"]) and any(a in drug_l for a in rule["antibiotics"]):
                alerts.append(rule["message"])
                codes.append(rule["code"])
                if rule["severity"] == "Mismatch":
                    escalated_severity = "Mismatch"
                elif escalated_severity is None:
                    escalated_severity = rule["severity"]

    if egfr is not None:
        matched_nitro_contra = False
        for rule in RENAL_RULES:
            if any(a in drug_l for a in rule["antibiotics"]) and egfr < rule["max_egfr"]:
                if rule["code"] == "renal_caution" and matched_nitro_contra:
                    continue
                if rule["code"] == "renal_contraindication":
                    matched_nitro_contra = True
                alerts.append(rule["message"])
                codes.append(rule["code"])
                if rule["severity"] == "Mismatch":
                    escalated_severity = "Mismatch"
                elif escalated_severity is None:
                    escalated_severity = rule["severity"]

    updated = dict(result)
    updated["safety_alerts"] = alerts

    if alerts:
        existing_verdict = str(updated.get("verdict", ""))
        if escalated_severity == "Mismatch":
            updated["verdict"] = "Mismatch"
        elif escalated_severity == "Caution" and existing_verdict.lower() == "safe":
            updated["verdict"] = "Caution"

        existing_guardrail = updated.get("guardrail_triggered")
        combined_codes = ([existing_guardrail] if existing_guardrail else []) + codes
        updated["guardrail_triggered"] = ", ".join(dict.fromkeys(combined_codes))

        extra_text = " ".join(alerts)
        base_exp = str(updated.get("explanation", "")).strip()
        updated["explanation"] = f"{extra_text} {base_exp}".strip()

    return updated
