
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FILE = BASE_DIR / "data" / "raw" / "referees.json"

with open(FILE, "r", encoding="utf-8") as f:
    content = f.read()

try:
    data = json.loads(content)
    print("JSON válido!")
    print(f"Total de registos: {len(data)}")

except json.JSONDecodeError as error:
    print("JSON inválido!")
    print(f"Linha: {error.lineno}")
    print(f"Coluna: {error.colno}")
    print(f"Posição: {error.pos}")
    print(f"Erro: {error.msg}")

    start = max(0, error.pos - 150)
    end = min(len(content), error.pos + 150)

    print("\n===== TEXTO PERTO DO ERRO =====")
    print(repr(content[start:end]))

    print("\n===== POSIÇÃO DO ERRO =====")
    print(repr(content[error.pos:error.pos + 1]))

    print("\n===== TAMANHO DO FICHEIRO =====")
    print(f"{FILE.stat().st_size:,} bytes")
