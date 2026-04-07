import random
import os


# ------------------------------------------------
# LOAD REPORT SETS SAFELY
# ------------------------------------------------
def load_report_sets(filepath):

    # Prevent crash if file missing
    if not os.path.exists(filepath):
        print(f"⚠ Report file missing: {filepath}")
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read().strip()

    # Prevent crash if file empty
    if not content:
        print(f"⚠ Report file empty: {filepath}")
        return []

    blocks = content.split("---")
    reports = []

    for block in blocks:
        lines = [l.strip() for l in block.split("\n") if l.strip()]

        # ensure meaningful report
        if len(lines) >= 4:
            reports.append(lines)

    return reports


# ------------------------------------------------
# GENERATE RANDOM RADIOLOGY REPORT
# ------------------------------------------------
def generate_random_report(stage):

    base = os.path.dirname(os.path.abspath(__file__))

    report_files = {
        "Early Stage": os.path.join(base, "report_sets", "early_stage.txt"),
        "Advanced Stage": os.path.join(base, "report_sets", "advanced_stage.txt")
    }

    file_path = report_files.get(stage)

    # If stage invalid
    if not file_path or not os.path.exists(file_path):
        return "\nRadiological report unavailable."

    # Read file
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    # Split reports using ---
    reports = [r.strip() for r in content.split('---') if r.strip()]

    if not reports:
        return "\nRadiological report unavailable."

    # Pick one randomly
    selected_report = random.choice(reports)

    # ✅ KEEP ORIGINAL FORMAT (DO NOT JOIN)
    report = (
        "\n\nRadiological Report\n"
        "----------------------\n"
        f"{selected_report}\n\n"
        "Impression:\n"
        "Findings correlate with the AI-predicted cirrhosis stage."
    )

    return report
