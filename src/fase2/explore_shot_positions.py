
from pathlib import Path
from collections import defaultdict
from statistics import median, mean
from decimal import Decimal
import ijson

BASE_DIR = Path(__file__).resolve().parents[2]

CLEANED_DIR = BASE_DIR / "data" / "processed" / "cleaned"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = RESULTS_DIR / "shot_positions_analysis.txt"

SHOT_TYPES = {"Shot", "Free kick shot", "Penalty"}

# Store only shot coordinates, not all 3.25M events.
groups = defaultdict(lambda: {"x": [], "y": []})
examples = []
invalid_shots = []
total_shots = 0


def percentile(values, percentage):
    if not values:
        return None

    ordered = sorted(values)
    index = (len(ordered) - 1) * percentage / 100

    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def describe(values):
    if not values:
        return "No data"

    return (
        f"Count: {len(values)}\n"
        f"Minimum: {min(values):.2f}\n"
        f"P10: {percentile(values, 10):.2f}\n"
        f"P25: {percentile(values, 25):.2f}\n"
        f"Mean: {mean(values):.2f}\n"
        f"Median: {median(values):.2f}\n"
        f"P75: {percentile(values, 75):.2f}\n"
        f"P90: {percentile(values, 90):.2f}\n"
        f"Maximum: {max(values):.2f}\n"
    )


files = sorted(CLEANED_DIR.glob("events_*_cleaned.json"))

if not files:
    raise FileNotFoundError("No cleaned event files found.")


for path in files:
    print(f"Analysing {path.name}")

    with open(path, "rb") as file:
        for record in ijson.items(file, "item"):

            event = record.get("event") or {}
            subevent = record.get("subEvent") or {}

            shot_type = subevent.get("name")

            if not (
                event.get("id") == 10
                or shot_type in SHOT_TYPES
            ):
                continue

            total_shots += 1
            shot_type = shot_type or "UNKNOWN"

            positions = record.get("positions") or []

            if not positions:
                invalid_shots.append(record.get("id"))
                continue

            position = positions[0]
            x = position.get("x")
            y = position.get("y")

            if not (
                isinstance(x, (int, float, Decimal))
                and not isinstance(x, bool)
                and isinstance(y, (int, float, Decimal))
                and not isinstance(y, bool)
                and 0 <= x <= 100
                and 0 <= y <= 100
            ):
                invalid_shots.append(record.get("id"))
                continue

            x = float(x)
            y = float(y)

            tags = record.get("tags") or []

            is_goal = any(
                isinstance(tag, dict)
                and str(tag.get("id")) == "101"
                for tag in tags
            )

            outcome = "Goal" if is_goal else "No Goal"

            # Separate shootout penalties.
            period = record.get("matchPeriod")
            context = (
                "Shootout"
                if period == "P"
                else "Match"
            )

            for group_key in (
                "All shots",
                f"Outcome: {outcome}",
                f"Type: {shot_type}",
                f"Type: {shot_type} | {outcome}",
                f"Context: {context}"
            ):
                groups[group_key]["x"].append(x)
                groups[group_key]["y"].append(y)

            if len(examples) < 20:
                examples.append({
                    "id": record.get("id"),
                    "type": shot_type,
                    "period": period,
                    "x": x,
                    "y": y,
                    "goal": is_goal
                })


with open(REPORT_FILE, "w", encoding="utf-8") as report:
    report.write("===== SHOT SPATIAL EXPLORATION =====\n\n")
    report.write(f"Total shot attempts: {total_shots}\n")
    report.write(
        f"Invalid or missing locations: {len(invalid_shots)}\n"
    )

    for group_name, coordinates in groups.items():
        report.write(f"\n===== {group_name} =====\n")

        report.write("\nX COORDINATE\n")
        report.write(describe(coordinates["x"]))

        report.write("\nY COORDINATE\n")
        report.write(describe(coordinates["y"]))

    report.write("\n===== INVALID SHOT IDS =====\n")

    for event_id in invalid_shots:
        report.write(f"{event_id}\n")

    report.write("\n===== FIRST 20 SHOTS =====\n")

    for shot in examples:
        report.write(f"{shot}\n")


print("\n===== COMPLETED =====")
print(f"Shots analysed: {total_shots:,}")
print(f"Invalid positions: {len(invalid_shots)}")
print(f"Report: {REPORT_FILE}")
