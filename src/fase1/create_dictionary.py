
import csv
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_tags_dictionary(path):
    dictionary = {}

    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        print("Colunas do ficheiro:", reader.fieldnames)

        columns = {
            column.strip().lower(): column
            for column in reader.fieldnames
        }

        id_column = next(
            (columns[name] for name in
             ("tag", "tag_id", "tagid", "id")
             if name in columns),
            None
        )

        name_column = next(
            (columns[name] for name in
             ("description", "label", "name", "tag_name")
             if name in columns),
            None
        )

        if id_column is None or name_column is None:
            raise ValueError(
                "Formato do tags2name.csv não reconhecido. "
                f"Colunas encontradas: {reader.fieldnames}"
            )

        for row in reader:
            tag_id = row[id_column].strip()
            name = row[name_column].strip()

            if tag_id and name:
                dictionary[str(int(tag_id))] = name

    return dictionary


# Carregar o dicionário de referência
tag_names = load_tags_dictionary(
    RAW_DIR / "tags2name.csv"
)

# Carregar os eventos
with open(
    RAW_DIR / "events_England.json",
    encoding="utf-8"
) as file:
    events = json.load(file)

# Contar todas as tags encontradas
tag_counts = Counter()

for event in events:
    for tag in event.get("tags", []):
        tag_counts[str(tag["id"])] += 1

# Construir dicionário com frequências
dictionary = {}

for tag_id in sorted(tag_counts, key=int):
    dictionary[tag_id] = {
        "name": tag_names.get(tag_id, "UNKNOWN"),
        "frequency": tag_counts[tag_id]
    }

# Guardar JSON para utilização nos próximos scripts
json_path = PROCESSED_DIR / "wyscout_dictionary.json"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(
        dictionary,
        file,
        indent=4,
        ensure_ascii=False
    )

# Criar relatório de análise
report_path = RESULTS_DIR / "dictionary_analysis.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("===== WYSCOUT TAG DICTIONARY =====\n\n")
    file.write(f"Total de eventos: {len(events)}\n")
    file.write(f"Tags distintas: {len(dictionary)}\n")

    file.write("\n===== TAGS ENCONTRADAS =====\n")

    for tag_id, info in dictionary.items():
        file.write(
            f"{tag_id} | {info['name']} "
            f"| Frequency: {info['frequency']}\n"
        )

    file.write("\n===== TAGS DESCONHECIDAS =====\n")

    unknown = [
        tag_id
        for tag_id, info in dictionary.items()
        if info["name"] == "UNKNOWN"
    ]

    if unknown:
        for tag_id in unknown:
            file.write(f"{tag_id}\n")
    else:
        file.write("None\n")

print(f"Dicionário guardado em: {json_path}")
print(f"Relatório guardado em: {report_path}")
