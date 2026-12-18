
import json
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
DICTIONARIES_DIR = BASE_DIR / "data" / "dictionaries"
RESULTS_DIR = BASE_DIR / "results"

DICTIONARIES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Carregar os eventos originais
EVENTS_FILE = RAW_DIR / "events_England.json"

with open(EVENTS_FILE, "r", encoding="utf-8") as file:
    events = json.load(file)

# Dicionários e contadores
event_names = defaultdict(Counter)
subevent_names = defaultdict(Counter)

event_counts = Counter()
subevent_counts = Counter()

for event in events:

    event_id = str(event["eventId"])
    event_name = event.get("eventName", "").strip()

    subevent_id = str(event["subEventId"])
    subevent_name = event.get("subEventName", "").strip()

    event_names[event_id][event_name] += 1
    subevent_names[(event_id, subevent_id)][subevent_name] += 1

    event_counts[event_id] += 1
    subevent_counts[(event_id, subevent_id)] += 1


# Criar dicionário organizado
events_dictionary = {}

for event_id in sorted(event_counts, key=int):

    # Nome mais frequente para o evento
    event_name = event_names[event_id].most_common(1)[0][0]

    events_dictionary[event_id] = {
        "name": event_name,
        "frequency": event_counts[event_id],
        "subevents": {}
    }

    for (parent_id, subevent_id), count in sorted(
            subevent_counts.items(),
            key=lambda item: (
                    int(item[0][0]),
                    int(item[0][1]) if item[0][1].isdigit() else -1
            )
    ):

        if parent_id != event_id:
            continue

        subevent_name = subevent_names[
            (event_id, subevent_id)
        ].most_common(1)[0][0]

        events_dictionary[event_id]["subevents"][subevent_id] = {
            "name": subevent_name,
            "frequency": count
        }


# Guardar o dicionário em JSON
OUTPUT_FILE = DICTIONARIES_DIR / "events_dictionary.json"

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        events_dictionary,
        file,
        indent=4,
        ensure_ascii=False
    )


# Criar relatório
REPORT_FILE = RESULTS_DIR / "events_dictionary_analysis.txt"

with open(REPORT_FILE, "w", encoding="utf-8") as file:

    file.write("===== WYSCOUT EVENTS DICTIONARY =====\n\n")

    file.write(f"Total events: {len(events)}\n")
    file.write(f"Distinct event types: {len(event_counts)}\n")
    file.write(
        f"Distinct event/subevent pairs: "
        f"{len(subevent_counts)}\n"
    )

    file.write("\n===== EVENT TYPES AND SUBTYPES =====\n")

    for event_id, event_info in events_dictionary.items():

        file.write(
            f"\n[{event_id}] {event_info['name']} "
            f"| Frequency: {event_info['frequency']}\n"
        )

        for subevent_id, subevent_info in (
            event_info["subevents"].items()
        ):

            file.write(
                f"    [{subevent_id}] "
                f"{subevent_info['name'] or 'UNNAMED'} "
                f"| Frequency: {subevent_info['frequency']}\n"
            )

    # Verificar IDs com nomes inconsistentes
    file.write("\n===== INCONSISTENT EVENT NAMES =====\n")

    inconsistent = 0

    for event_id, names in event_names.items():
        if len(names) > 1:
            inconsistent += 1
            file.write(f"Event {event_id}: {dict(names)}\n")

    for ids, names in subevent_names.items():
        if len(names) > 1:
            inconsistent += 1
            file.write(f"Subevent {ids}: {dict(names)}\n")

    if inconsistent == 0:
        file.write("None\n")

    # Verificar nomes em falta
    file.write("\n===== UNNAMED EVENTS =====\n")

    unnamed = []

    for event_id, names in event_names.items():
        if "" in names:
            unnamed.append(f"Event {event_id}")

    for (event_id, subevent_id), names in subevent_names.items():
        if "" in names:
            unnamed.append(
                f"Event {event_id}, Subevent {subevent_id}"
            )

    if unnamed:
        file.write("\n".join(unnamed) + "\n")
    else:
        file.write("None\n")


print(f"Dictionary saved: {OUTPUT_FILE}")
print(f"Report saved: {REPORT_FILE}")
