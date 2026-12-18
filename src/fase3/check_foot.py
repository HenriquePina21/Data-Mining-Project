
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path("data/raw")
path = root / "players.json"

if not path.exists():
    path = root / "players" / "players.json"

with path.open(encoding="utf-8") as file:
    players = json.load(file)

counts = Counter()
groups = defaultdict(list)

for player in players:
    value = player.get("foot")
    normalized = str(value).strip().lower() if value is not None else "<missing>"

    counts[normalized] += 1
    groups[normalized].append({
        "id": player.get("wyId"),
        "name": player.get("shortName"),
        "foot": value
    })

print("===== VALORES DO CAMPO FOOT =====")

for value, count in counts.most_common():
    print(f"{value}: {count}")

print("\n===== JOGADORES SEM LEFT/RIGHT =====")

for value, players_group in groups.items():
    if value in ("left", "right"):
        continue

    print(f"\nValor: {value}")
    for player in players_group:
        print(
            f"  {player['id']} | "
            f"{player['name']} | "
            f"{player['foot']}"
        )
