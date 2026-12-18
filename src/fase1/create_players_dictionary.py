import json
from pathlib import Path
from collections import Counter
import re

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

import re

def decode_unicode(text):
    if not isinstance(text, str):
        return text

    def replace_unicode(match):
        return chr(int(match.group(1), 16))

    return re.sub(
        r"\\u([0-9a-fA-F]{4})",
        replace_unicode,
        text
    )

# Carregar os jogadores
with open(RAW_DIR / "players.json", encoding="utf-8") as file:
    players = json.load(file)

# Criar o dicionário
players_dictionary = {}

for player in players:
    player_id = str(player["wyId"])

    players_dictionary[player_id] = {
        "name": decode_unicode(player.get("shortName", "")),
        "position": decode_unicode(
            player.get("role", {}).get("name", "UNKNOWN")
        ),
        "nationality": decode_unicode(
            player.get("passportArea", {}).get("name", "UNKNOWN")
        )
    }

# Guardar o dicionário em JSON
output_file = PROCESSED_DIR / "players_dictionary.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        players_dictionary,
        file,
        indent=4,
        ensure_ascii=False
    )

# Estatísticas para o relatório
positions = Counter(
    player["position"]
    for player in players_dictionary.values()
)

nationalities = Counter(
    player["nationality"]
    for player in players_dictionary.values()
)

# Criar relatório
report_file = RESULTS_DIR / "players_dictionary_analysis.txt"

with open(report_file, "w", encoding="utf-8") as file:
    file.write("===== PLAYERS DICTIONARY =====\n\n")
    file.write(f"Total de jogadores: {len(players_dictionary)}\n")

    file.write("\n===== POSITIONS =====\n")
    for position, count in positions.most_common():
        file.write(f"{position}: {count}\n")

    file.write("\n===== NATIONALITIES =====\n")
    for nationality, count in nationalities.most_common():
        file.write(f"{nationality}: {count}\n")

    file.write("\n===== PLAYERS =====\n")

    for player_id, info in players_dictionary.items():
        file.write(
            f"{player_id} | "
            f"{info['name']} | "
            f"{info['position']} | "
            f"{info['nationality']}\n"
        )

print(f"Dicionário guardado em: {output_file}")
print(f"Relatório guardado em: {report_file}")
