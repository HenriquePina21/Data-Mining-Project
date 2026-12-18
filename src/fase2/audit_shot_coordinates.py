
from pathlib import Path
from collections import Counter
import json
import ijson

BASE_DIR = Path(__file__).resolve().parents[2]

CLEANED_DIR = BASE_DIR / "data" / "processed" / "cleaned"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = RESULTS_DIR / "shot_coordinates_audit.txt"

SHOT_TYPES = {"Shot", "Free kick shot", "Penalty"}

shots_by_period = Counter()
suspicious_by_type = Counter()
suspicious_by_period = Counter()

suspicious_shots = []
penalty_outliers = []
total_shots = 0


def info(record, key):
    value = record.get(key)
    return value if isinstance(value, dict) else {}


for path in sorted(CLEANED_DIR.glob("events_*_cleaned.json")):
    print(f"Auditing {path.name}")

    with open(path, "rb") as file:
        for record in ijson.items(file, "item"):

            event = info(record, "event")
            subevent = info(record, "subEvent")

            shot_type = subevent.get("name")

            if not (
                event.get("id") == 10
                or shot_type in SHOT_TYPES
            ):
                continue

            total_shots += 1

            positions = record.get("positions") or []
            if not positions:
                continue

            x = float(positions[0]["x"])
            y = float(positions[0]["y"])

            period = record.get("matchPeriod", "UNKNOWN")
            shots_by_period[period] += 1

            match = info(record, "match")
            player = info(record, "player")
            team = info(record, "team")

            tags = record.get("tags") or []

            is_goal = any(
                isinstance(tag, dict)
                and str(tag.get("id")) == "101"
                for tag in tags
            )

            details = {
                "event_id": record.get("id"),
                "match_id": match.get("id"),
                "match": match.get("name"),
                "competition": match.get("competition_name"),
                "player": player.get("name"),
                "team": team.get("name"),
                "type": shot_type,
                "period": period,
                "event_sec": float(record.get("eventSec", 0)),
                "x": x,
                "y": y,
                "goal": is_goal
            }

            # Shots in the opposite half
            if x < 50:
                suspicious_shots.append(details)
                suspicious_by_type[shot_type] += 1
                suspicious_by_period[period] += 1

            # Penalties far from their expected location
            if shot_type == "Penalty" and (
                x < 85 or x > 95 or abs(y - 50) > 5
            ):
                penalty_outliers.append(details)


with open(REPORT_FILE, "w", encoding="utf-8") as report:

    report.write("===== SHOT COORDINATES AUDIT =====\n\n")
    report.write(f"Total shots: {total_shots}\n")
    report.write(f"Shots with X < 50: {len(suspicious_shots)}\n")
    report.write(f"Penalty outliers: {len(penalty_outliers)}\n")

    report.write("\n===== SHOTS BY PERIOD =====\n")
    for period, count in shots_by_period.most_common():
        report.write(f"{period}: {count}\n")

    report.write("\n===== X < 50 BY TYPE =====\n")
    for shot_type, count in suspicious_by_type.most_common():
        report.write(f"{shot_type}: {count}\n")

    report.write("\n===== X < 50 BY PERIOD =====\n")
    for period, count in suspicious_by_period.most_common():
        report.write(f"{period}: {count}\n")

    report.write("\n===== PENALTY OUTLIERS =====\n")
    for shot in penalty_outliers:
        report.write(
            json.dumps(shot, ensure_ascii=False) + "\n"
        )

    report.write("\n===== SHOTS WITH X < 50 =====\n")
    for shot in suspicious_shots:
        report.write(
            json.dumps(shot, ensure_ascii=False) + "\n"
        )


print("\n===== AUDIT COMPLETED =====")
print(f"Total shots: {total_shots:,}")
print(f"Shots with X < 50: {len(suspicious_shots)}")
print(f"Penalty outliers: {len(penalty_outliers)}")
print(f"Report: {REPORT_FILE}")
