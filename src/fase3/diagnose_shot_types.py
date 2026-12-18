
"""
PRE-M5 DIAGNOSTICS

1. Recover shot body part from Wyscout cleaned events.
2. Analyze counts/goals by body part, shot type and player.
3. Audit historical geometric OOF xG calibration.
4. Save compact reports without changing model datasets.

Run:
    python src/fase3/diagnose_shot_types.py

Requires:
    pip install ijson numpy
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import ijson
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

MODELING = ROOT / "data/processed/modeling"

EVENTS_FILE = (
    ROOT
    / "data/processed/cleaned"
    / "events_England_cleaned.json"
)

TRAIN_FILE = MODELING / "premier_league_train.csv"
TEST_FILE = MODELING / "premier_league_test.csv"

OOF_FILE = (
    ROOT
    / "results/m4_local_logistic"
    / "m4_historical_oof.csv"
)

OUTPUT = ROOT / "results/pre_m5_diagnostics"

BODY_PART_TAGS = {
    401: "left_foot",
    402: "right_foot",
    403: "head_or_other",
}

CALIBRATION_BINS = [
    0.0, 0.025, 0.05, 0.10, 0.15,
    0.20, 0.30, 0.40, 0.60, 0.80, 1.0,
]

MIN_PLAYER_SHOTS = 10


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def load_modeling_shots():
    shots = {}

    for split, path in [
        ("train", TRAIN_FILE),
        ("test", TEST_FILE),
    ]:
        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            for row in csv.DictReader(f):
                event_id = int(row["event_id"])

                if event_id in shots:
                    raise ValueError(
                        f"Duplicate shot ID: {event_id}"
                    )

                player_raw = row["player_id"]

                shots[event_id] = {
                    "event_id": event_id,
                    "split": split,
                    "match_id": int(row["match_id"]),
                    "player_id": (
                        int(player_raw)
                        if player_raw.strip()
                        else None
                    ),
                    "shot_type": row.get(
                        "shot_type", "unknown"
                    ),
                    "is_goal": int(row["is_goal"]),
                    "body_part": "not_found",
                    "body_part_tag_count": 0,
                    "player_name": "",
                }

    return shots


def get_tag_ids(event):
    result = set()

    for tag in event.get("tags", []):
        if isinstance(tag, dict):
            value = tag.get("id")
        else:
            value = tag

        try:
            result.add(int(value))
        except (ValueError, TypeError):
            pass

    return result


def get_player_name(event):
    player = event.get("player") or {}

    if isinstance(player, dict):
        return str(player.get("name") or "")

    return ""


def recover_body_parts(shots):
    if not EVENTS_FILE.exists():
        raise FileNotFoundError(EVENTS_FILE)

    found = set()
    processed = 0

    print("Reading cleaned events in streaming mode...")

    with EVENTS_FILE.open("rb") as f:
        for event in ijson.items(
            f, "item", use_float=True
        ):
            processed += 1

            event_id = event.get("id")

            try:
                event_id = int(event_id)
            except (TypeError, ValueError):
                continue

            if event_id not in shots:
                continue

            if event_id in found:
                raise ValueError(
                    f"Duplicate cleaned event: {event_id}"
                )

            found.add(event_id)

            shot = shots[event_id]
            tags = get_tag_ids(event)

            matches = [
                BODY_PART_TAGS[tag]
                for tag in sorted(BODY_PART_TAGS)
                if tag in tags
            ]

            if len(matches) == 1:
                body_part = matches[0]
            elif len(matches) == 0:
                body_part = "unknown"
            else:
                body_part = "conflicting_tags"

            shot["body_part"] = body_part
            shot["body_part_tag_count"] = len(matches)
            shot["player_name"] = get_player_name(event)

            # Retain this for diagnosing any mismatch
            # between the modeling CSV and raw event.
            subevent = event.get("subEvent") or {}

            if isinstance(subevent, dict):
                shot["wyscout_sub_event"] = str(
                    subevent.get("name") or ""
                )
            else:
                shot["wyscout_sub_event"] = ""

    print(f"Events scanned: {processed:,}")
    print(f"Model shots found: {len(found):,}")
    print(
        f"Model shots not found: "
        f"{len(shots) - len(found):,}"
    )


def group_summary(shots, keys):
    groups = defaultdict(list)

    for shot in shots.values():
        key = tuple(
            shot.get(column, "")
            for column in keys
        )
        groups[key].append(shot)

    rows = []

    for key, records in groups.items():
        n = len(records)
        goals = sum(
            r["is_goal"] for r in records
        )

        row = dict(zip(keys, key))

        row.update({
            "shots": n,
            "goals": goals,
            "conversion_pct": round(
                100 * goals / n, 4
            ),
        })

        rows.append(row)

    return sorted(
        rows,
        key=lambda r: (
            -r["shots"],
            str(tuple(r[k] for k in keys)),
        ),
    )


def player_summary(shots):
    groups = defaultdict(list)

    for shot in shots.values():
        groups[shot["player_id"]].append(shot)

    rows = []

    for player_id, records in groups.items():
        names = [
            r["player_name"]
            for r in records
            if r["player_name"]
        ]

        total = len(records)
        goals = sum(
            r["is_goal"] for r in records
        )

        counts = Counter(
            r["body_part"] for r in records
        )

        rows.append({
            "player_id": player_id,
            "player_name": (
                names[0] if names else ""
            ),
            "shots": total,
            "goals": goals,
            "conversion_pct": round(
                100 * goals / total, 4
            ),
            "left_foot_shots": counts["left_foot"],
            "right_foot_shots": counts["right_foot"],
            "head_or_other_shots": counts[
                "head_or_other"
            ],
            "unknown_shots": (
                counts["unknown"]
                + counts["not_found"]
                + counts["conflicting_tags"]
            ),
        })

    return sorted(
        rows,
        key=lambda r: -r["shots"],
    )


def load_oof(shots):
    records = []

    if not OOF_FILE.exists():
        raise FileNotFoundError(OOF_FILE)

    with OOF_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            event_id = int(row["event_id"])

            if event_id not in shots:
                raise ValueError(
                    f"Unknown OOF event: {event_id}"
                )

            if shots[event_id]["split"] != "train":
                raise ValueError(
                    "Test shot found in OOF history"
                )

            raw_p = row["geometric_oof_xg"].strip()

            # Earliest chronological warmup shots do
            # not have a usable historical OOF estimate.
            if not raw_p:
                continue

            p = float(raw_p)

            if not np.isfinite(p):
                continue

            if not 0 <= p <= 1:
                raise ValueError(
                    f"Invalid OOF xG: {event_id}"
                )

            shot = shots[event_id]

            records.append({
                "event_id": event_id,
                "player_id": shot["player_id"],
                "body_part": shot["body_part"],
                "is_goal": shot["is_goal"],
                "oof_xg": p,
                "oof_fold": row.get(
                    "oof_fold", ""
                ),
            })

    return records


def calibration_summary(records, label):
    n = len(records)

    if not n:
        return {
            "group": label,
            "shots": 0,
            "goals": 0,
            "expected_goals": 0,
            "goals_minus_xg": 0,
            "observed_rate_pct": 0,
            "predicted_rate_pct": 0,
            "brier": None,
        }

    y = np.array([
        r["is_goal"] for r in records
    ], dtype=float)

    p = np.array([
        r["oof_xg"] for r in records
    ], dtype=float)

    return {
        "group": label,
        "shots": n,
        "goals": int(y.sum()),
        "expected_goals": round(float(p.sum()), 5),
        "goals_minus_xg": round(
            float(y.sum() - p.sum()), 5
        ),
        "observed_rate_pct": round(
            float(100 * y.mean()), 4
        ),
        "predicted_rate_pct": round(
            float(100 * p.mean()), 4
        ),
        "brier": round(
            float(np.mean((y - p) ** 2)), 7
        ),
    }


def audit_oof_calibration(records):
    rows = [
        calibration_summary(records, "ALL")
    ]

    folds = sorted({
        str(r["oof_fold"])
        for r in records
    })

    for fold in folds:
        subset = [
            r for r in records
            if str(r["oof_fold"]) == fold
        ]

        rows.append(
            calibration_summary(
                subset, f"fold_{fold}"
            )
        )

    for body_part in [
        "left_foot",
        "right_foot",
        "head_or_other",
        "unknown",
        "conflicting_tags",
        "not_found",
    ]:
        subset = [
            r for r in records
            if r["body_part"] == body_part
        ]

        if subset:
            rows.append(
                calibration_summary(
                    subset,
                    f"body_part_{body_part}",
                )
            )

    for i in range(len(CALIBRATION_BINS) - 1):
        low = CALIBRATION_BINS[i]
        high = CALIBRATION_BINS[i + 1]

        subset = [
            r for r in records
            if (
                low <= r["oof_xg"] < high
                or (
                    i == len(CALIBRATION_BINS) - 2
                    and r["oof_xg"] == 1.0
                )
            )
        ]

        if subset:
            rows.append(
                calibration_summary(
                    subset,
                    f"xg_{low:.3f}_{high:.3f}",
                )
            )

    return rows


def create_report(
    shots,
    types,
    players,
    oof,
    calibration,
):
    train = sum(
        r["split"] == "train"
        for r in shots.values()
    )

    test = sum(
        r["split"] == "test"
        for r in shots.values()
    )

    lines = [
        "===== PRE-M5 DIAGNOSTICS =====",
        "",
        f"Total non-penalty shots: {len(shots)}",
        f"Train shots: {train}",
        f"Test shots: {test}",
        "",
        "===== BODY PART BY SPLIT =====",
        "",
    ]

    for row in types:
        lines.append(
            f"{row['split']:5} "
            f"{row['body_part']:19} "
            f"Shots={row['shots']:5} "
            f"Goals={row['goals']:4} "
            f"Conversion={row['conversion_pct']:6.2f}%"
        )

    lines.extend([
        "",
        "===== HISTORICAL OOF CALIBRATION =====",
        "",
        f"OOF shots: {len(oof)}",
        "",
    ])

    for row in calibration:
        lines.append(
            f"{row['group']:28} "
            f"n={row['shots']:5} "
            f"G={row['goals']:4} "
            f"xG={row['expected_goals']:8.2f} "
            f"G-xG={row['goals_minus_xg']:+8.2f}"
        )

    lines.extend([
        "",
        "===== PLAYERS WITH MOST SHOTS =====",
        "",
    ])

    for row in players[:25]:
        lines.append(
            f"{str(row['player_id']):>7} "
            f"{row['player_name'][:23]:23} "
            f"Shots={row['shots']:3} "
            f"Goals={row['goals']:2} "
            f"L={row['left_foot_shots']:3} "
            f"R={row['right_foot_shots']:3} "
            f"H/O={row['head_or_other_shots']:3}"
        )

    lines.extend([
        "",
        "===== NOTES =====",
        "",
        "1. Raw conversion rates are descriptive only.",
        "2. They must not be used directly as player xG.",
        "3. Tag 403 means head OR other body part.",
        "4. OOF estimates exclude warmup rows without xG.",
        "5. Calibration is evaluated on historical train",
        "   events only, not the official test.",
        "6. This script does not train a new model.",
    ])

    report = "\n".join(lines)

    (OUTPUT / "pre_m5_report.txt").write_text(
        report + "\n",
        encoding="utf-8",
    )

    print(report)


def main():
    OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    print("===== PRE-M5 DIAGNOSTICS =====")

    shots = load_modeling_shots()

    print(f"Model shots: {len(shots):,}")

    recover_body_parts(shots)

    records = sorted(
        shots.values(),
        key=lambda r: r["event_id"],
    )

    save_csv(
        OUTPUT / "shot_body_parts.csv",
        records,
    )

    types = group_summary(
        shots,
        ["split", "body_part"],
    )

    save_csv(
        OUTPUT / "body_part_summary.csv",
        types,
    )

    type_details = group_summary(
        shots,
        ["split", "shot_type", "body_part"],
    )

    save_csv(
        OUTPUT / "shot_type_summary.csv",
        type_details,
    )

    player_rows = player_summary(shots)

    save_csv(
        OUTPUT / "player_body_part_summary.csv",
        player_rows,
    )

    player_body = group_summary(
        shots,
        [
            "split",
            "player_id",
            "body_part",
        ],
    )

    save_csv(
        OUTPUT / "player_body_part_detailed.csv",
        player_body,
    )

    oof = load_oof(shots)

    calibration = audit_oof_calibration(oof)

    save_csv(
        OUTPUT / "historical_oof_calibration.csv",
        calibration,
    )

    create_report(
        shots,
        types,
        player_rows,
        oof,
        calibration,
    )

    print("\n===== GENERATED FILES =====")

    for path in sorted(OUTPUT.iterdir()):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
