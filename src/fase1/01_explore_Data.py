
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
RESULTS_DIR = BASE_DIR / "results"

# Criar a pasta results caso não exista
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Carregar os dados
with open(DATA_DIR / "events_England.json", encoding="utf-8") as file:
    events = json.load(file)

with open(DATA_DIR / "players.json", encoding="utf-8") as file:
    players = json.load(file)

# Ficheiro de resultados
OUTPUT_FILE = RESULTS_DIR / "data_analisis.txt"

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    # Informação dos eventos
    file.write("===== DATASET DE EVENTOS =====\n")
    file.write(f"Total de eventos: {len(events)}\n")
    file.write(f"Tipo de dados: {type(events)}\n")

    file.write("\nPrimeiro evento:\n")
    file.write(json.dumps(events[0], indent=4, ensure_ascii=False))

    # Informação dos jogadores
    file.write("\n\n===== DATASET DE JOGADORES =====\n")
    file.write(f"Total de jogadores: {len(players)}\n")
    file.write(f"Tipo de dados: {type(players)}\n")

    file.write("\nPrimeiro jogador:\n")
    file.write(json.dumps(players[0], indent=4, ensure_ascii=False))


    # Análise dos tipos de eventos
    file.write("\n\n===== TIPOS DE EVENTOS =====\n")

    event_counts = Counter(
        event["eventName"] for event in events
    )

    for event_name, count in event_counts.most_common():
        file.write(f"{event_name}: {count}\n")

    # Análise dos subtipos de eventos
    file.write("\n===== SUBTIPOS DE EVENTOS =====\n")

    subevent_counts = Counter(
        event["subEventName"] for event in events
    )

    for subevent_name, count in subevent_counts.most_common():
        file.write(f"{subevent_name}: {count}\n")

    # Número de jogos
    file.write("\n===== JOGOS =====\n")

    matches = set(
        event["matchId"] for event in events
    )

    file.write(f"Total de jogos: {len(matches)}\n")

    # Análise de um remate
    file.write("\n===== EXEMPLO DE REMATE =====\n")

    shot = next(
        event for event in events
        if event["eventName"] == "Shot"
    )

    file.write(json.dumps(shot, indent=4, ensure_ascii=False))
    file.write("\n")


print(f"Análise guardada com sucesso em: {OUTPUT_FILE}")
