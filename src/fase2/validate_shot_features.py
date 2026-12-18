
from pathlib import Path
from collections import Counter

import ijson

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "shots" / "premier_league_shots.json"
)

REPORT_FILE = (
    BASE_DIR / "results"
    / "premier_league_spatial_validation.txt"
)

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

stats = Counter()
distance_values = []
angle_values = []
suspicious_records = []


def add_suspicious(shot, reasons):
    suspicious_records.append({
        "event_id": shot.get("event_id"),
        "match_id": shot.get("match_id"),
        "shot_type": shot.get("shot_type"),
        "is_goal": shot.get("target", {}).get("is_goal"),
        "features": shot.get("features"),
        "reasons": reasons
    })


with open(INPUT_FILE, "rb") as file:
    for shot in ijson.items(file, "item", use_float=True):

        stats["total_shots"] += 1

        features = shot.get("features", {})
        target = shot.get("target", {})

        x = features.get("x")
        y = features.get("y")
        distance = features.get("distance_to_goal_m")
        angle = features.get("shot_angle_deg")

        shot_type = shot.get("shot_type")
        goal = target.get("is_goal") == 1

        reasons = []

        if shot_type == "Penalty":
            stats["penalties"] += 1
        else:
            stats["non_penalty_shots"] += 1
            stats["non_penalty_goals"] += int(goal)

        if distance is None or angle is None:
            stats["missing_spatial_features"] += 1
            reasons.append("Missing distance or angle")
        else:
            distance_values.append(distance)
            angle_values.append(angle)

            if distance < 0:
                reasons.append("Negative distance")

            if angle < 0 or angle > 180:
                reasons.append("Angle outside 0-180 degrees")

            if angle >= 90:
                stats["angles_ge_90"] += 1
                reasons.append("Angle >= 90 degrees")

            if distance < 2:
                stats["distances_lt_2m"] += 1
                reasons.append("Distance < 2 metres")

            if distance > 60:
                stats["distances_gt_60m"] += 1
                reasons.append("Distance > 60 metres")

        if x == 100:
            stats["x_equals_100"] += 1
            reasons.append("X equals 100")

        if x is not None and x < 50:
            stats["x_below_50"] += 1
            reasons.append("X below 50")

        if reasons:
            add_suspicious(shot, reasons)


with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write("===== SPATIAL FEATURE VALIDATION =====\n\n")

    for key, value in stats.items():
        report.write(f"{key}: {value}\n")

    report.write(
        f"\nTotal flagged observations: "
        f"{len(suspicious_records)}\n"
    )

    if distance_values:
        report.write(
            f"\nMin distance: {min(distance_values):.4f}\n"
            f"Max distance: {max(distance_values):.4f}\n"
        )

    if angle_values:
        report.write(
            f"Min angle: {min(angle_values):.4f}\n"
            f"Max angle: {max(angle_values):.4f}\n"
        )

    report.write("\n===== FLAGGED REMATES =====\n")

    for item in suspicious_records:
        report.write(
            f"\nEvent: {item['event_id']}\n"
            f"Match: {item['match_id']}\n"
            f"Type: {item['shot_type']}\n"
            f"Goal: {item['is_goal']}\n"
            f"Features: {item['features']}\n"
            f"Reasons: {', '.join(item['reasons'])}\n"
        )


print("===== VALIDATION COMPLETED =====")

for key, value in stats.items():
    print(f"{key}: {value}")

print(f"Flagged observations: {len(suspicious_records)}")
print(f"Report: {REPORT_FILE}")
