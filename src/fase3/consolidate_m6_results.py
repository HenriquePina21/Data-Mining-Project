
"""
CONSOLIDATE M6 RESULTS
======================

Consolidate:
  1. Original predictive evaluation
  2. M6-Profile training coverage
  3. Audited maximum-danger zones
  4. Temporal stability of the zones
  5. Retrospective performance on later shots

No model fitting or prediction.

Output:
  results/m6/final/
    m6_final_report.md
    m6_final_report.txt
    m6_original_performance.csv
    m6_zone_efficiency.csv
    m6_temporal_stability.csv
    m6_source_inventory.csv

Run:
  python src/fase3/consolidate_m6_results.py
"""

import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results/m6"
MAPS = RESULTS / "profile/maps"
TEMPORAL = RESULTS / "profile/temporal_stability"
OUTPUT = RESULTS / "final"


# Original frozen evaluation results.
# These are NOT new M6-Profile evaluations.
ORIGINAL_PERFORMANCE = [
    {
        "model": "M6-Global",
        "brier": 0.081959,
        "log_loss": 0.284764,
        "auc": 0.786457,
        "evaluation": "Original chronological test",
    },
    {
        "model": "M6-Player",
        "brier": 0.081940,
        "log_loss": 0.284435,
        "auc": 0.787792,
        "evaluation": "Original chronological test",
    },
    {
        "model": "M6-Player-Type",
        "brier": 0.081938,
        "log_loss": 0.284419,
        "auc": 0.787985,
        "evaluation": "Original chronological test",
    },
    {
        "model": "M6-H",
        "brier": 0.082001,
        "log_loss": 0.284614,
        "auc": 0.787546,
        "evaluation": "Original chronological test",
    },
]


FINISH_LABELS = {
    "dominant_foot": "Pé dominante",
    "weak_foot": "Pé não dominante",
    "head_or_other": "Cabeça/outra",
    "dominant_left": "Pé esquerdo dominante",
    "dominant_right": "Pé direito dominante",
}


def read_csv(path):
    if not path.is_file():
        return []

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return

    columns = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=columns,
        )
        writer.writeheader()
        writer.writerows(rows)


def number(value, default=None):
    if value is None:
        return default

    text = str(value).strip()

    if text.lower() in (
        "",
        "none",
        "nan",
        "n/a",
    ):
        return default

    try:
        result = float(text)
    except (TypeError, ValueError):
        return default

    return (
        result
        if math.isfinite(result)
        else default
    )


def integer(value, default=0):
    result = number(value)

    return (
        int(result)
        if result is not None
        else default
    )


def boolean(value):
    return str(value).strip().lower() in (
        "true",
        "1",
        "yes",
    )


def fmt(value, digits=3):
    return (
        f"{value:.{digits}f}"
        if value is not None
        else "N/A"
    )


def percentage(value, digits=1):
    return (
        f"{100 * value:.{digits}f}%"
        if value is not None
        else "N/A"
    )


def md_table(headers, rows):
    if not rows:
        return "_Sem dados disponíveis._\n"

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(
            "---" for _ in headers
        ) + " |",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join(
                str(value).replace("|", "/")
                for value in row
            ) + " |"
        )

    return "\n".join(lines) + "\n"


# ============================================================
# MODEL COVERAGE
# ============================================================

def load_profile_metrics():
    path = (
        RESULTS
        / "profile/profile_metrics.json"
    )

    if not path.is_file():
        return None

    with path.open(
        "r",
        encoding="utf-8",
    ) as stream:
        return json.load(stream)


# ============================================================
# AUDITED DANGER ZONES
# ============================================================

def consolidate_zone_audits():
    output = []
    sources = []

    for file in sorted(
        MAPS.glob(
            "*/audited_zone_summary.csv"
        )
    ):
        rows = read_csv(file)

        if not rows:
            continue

        sources.append(file)

        for row in rows:
            identified = boolean(
                row.get("zone_exists")
            )

            shots = integer(
                row.get(
                    "eligible_shots_inside_zone"
                )
            )

            goals = integer(
                row.get(
                    "eligible_goals_inside_zone"
                )
            )

            expected = number(
                row.get(
                    "eligible_xg_inside_zone"
                ),
                0.0,
            )

            raw_shots = integer(
                row.get("shots_inside_zone")
            )

            raw_goals = integer(
                row.get("goals_inside_zone")
            )

            ratio = (
                goals / expected
                if expected > 0
                else None
            )

            output.append({
                "player_id": integer(
                    row.get("player_id")
                ),
                "player_name": row.get(
                    "player_name",
                    "",
                ),
                "finish_type": row.get(
                    "scenario",
                    "",
                ),
                "zone_identified": identified,
                "zone_area_m2": number(
                    row.get("zone_area_m2"),
                    0.0,
                ),
                "all_shots_inside": raw_shots,
                "all_goals_inside": raw_goals,
                "conversion_pct": (
                    100 * raw_goals / raw_shots
                    if raw_shots
                    else None
                ),
                "eligible_shots_inside": shots,
                "eligible_goals_inside": goals,
                "eligible_xg_inside": expected,
                "goals_minus_xg": (
                    goals - expected
                    if identified
                    else None
                ),
                "goals_per_xg": ratio,
                "former_test_shots_inside": integer(
                    row.get(
                        "former_test_shots_inside_zone"
                    )
                ),
                "former_test_goals_inside": integer(
                    row.get(
                        "former_test_goals_inside_zone"
                    )
                ),
                "peak_x_m": number(
                    row.get("peak_x_m")
                ),
                "peak_y_m": number(
                    row.get("peak_y_m")
                ),
                "source_file": str(
                    file.relative_to(ROOT)
                ),
            })

    output.sort(
        key=lambda row: (
            row["player_name"],
            row["finish_type"],
        )
    )

    return output, sources


# ============================================================
# TEMPORAL STABILITY
# ============================================================

def consolidate_temporal():
    path = (
        TEMPORAL
        / "temporal_stability_summary.csv"
    )

    raw = read_csv(path)

    output = []

    for row in raw:
        output.append({
            "player_id": integer(
                row.get("player_id")
            ),
            "player_name": row.get(
                "player_name",
                "",
            ),
            "finish_type": row.get(
                "scenario",
                "",
            ),
            "old_zone": boolean(
                row.get("old_zone_identified")
            ),
            "current_zone": boolean(
                row.get("current_zone_identified")
            ),
            "old_area_m2": number(
                row.get("old_zone_area_m2"),
                0.0,
            ),
            "current_area_m2": number(
                row.get("current_zone_area_m2"),
                0.0,
            ),
            "iou": number(
                row.get("zone_iou")
            ),
            "old_zone_retention": number(
                row.get("old_zone_retention")
            ),
            "future_total_shots": integer(
                row.get("future_total_shots")
            ),
            "future_inside_shots": integer(
                row.get("future_inside_shots")
            ),
            "future_inside_goals": integer(
                row.get("future_inside_goals")
            ),
            "future_global_xg": number(
                row.get(
                    "future_inside_global_xg"
                ),
                0.0,
            ),
            "future_profile_xg": number(
                row.get(
                    "future_inside_profile_xg"
                ),
                0.0,
            ),
            "brier_global": number(
                row.get("brier_global_inside")
            ),
            "brier_profile": number(
                row.get("brier_profile_inside")
            ),
            "brier_difference": number(
                row.get(
                    "brier_difference_inside"
                )
            ),
        })

    output.sort(
        key=lambda row: (
            row["player_name"],
            row["finish_type"],
        )
    )

    return output, path


# ============================================================
# RETROSPECTIVE AGGREGATE
# ============================================================

def aggregate_future_shots():
    path = (
        TEMPORAL / "temporal_future_shots.csv"
    )

    rows = read_csv(path)

    # Deduplicate if an event appears more than
    # once in the same scenario.
    unique = {}

    for row in rows:
        key = (
            row.get("player_id"),
            row.get("scenario"),
            row.get("event_id"),
        )

        if key in unique:
            raise ValueError(
                "Duplicate retrospective shot: "
                f"{key}"
            )

        unique[key] = row

    inside = [
        row
        for row in unique.values()
        if boolean(row.get("inside_old_zone"))
    ]

    if not inside:
        return None

    goals = []
    global_xg = []
    profile_xg = []

    for row in inside:
        y = integer(
            row.get("is_goal")
        )

        pg = number(
            row.get("old_global_xg")
        )

        pp = number(
            row.get("old_profile_xg")
        )

        if pg is None or pp is None:
            raise ValueError(
                "Missing old-model prediction "
                "in retrospective comparison."
            )

        goals.append(y)
        global_xg.append(pg)
        profile_xg.append(pp)

    n = len(goals)

    global_brier = sum(
        (y - p)**2
        for y, p in zip(
            goals,
            global_xg,
        )
    ) / n

    profile_brier = sum(
        (y - p)**2
        for y, p in zip(
            goals,
            profile_xg,
        )
    ) / n

    return {
        "shots": n,
        "goals": sum(goals),
        "global_xg": sum(global_xg),
        "profile_xg": sum(profile_xg),
        "global_brier": global_brier,
        "profile_brier": profile_brier,
        "brier_difference": (
            profile_brier - global_brier
        ),
        "source_file": str(
            path.relative_to(ROOT)
        ),
    }


# ============================================================
# REPORT
# ============================================================

def build_report(
    profile_metrics,
    zones,
    temporal,
    future_aggregate,
):
    now = datetime.now(
        timezone.utc
    ).strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    lines = [
        "# M6 — Relatório consolidado",
        "",
        f"Gerado em: {now}",
        "",
        "## 1. Objetivo",
        "",
        "O M6-Global estima a probabilidade "
        "de golo a partir das características "
        "do remate, sem utilizar a identidade "
        "individual do jogador.",
        "",
        "O M6-Profile adapta essa referência "
        "ao histórico individual por tipo "
        "de finalização e posição.",
        "",
        "O resultado principal é um conjunto "
        "de mapas individuais de periculosidade "
        "e de Zonas de Perigo Máximo.",
        "",
        "## 2. Dados e cobertura",
        "",
    ]

    if profile_metrics:
        p = profile_metrics

        lines.extend([
            f"- Remates preparados: "
            f"{p.get('prepared_shots', 'N/A')}",
            f"- Treino original: "
            f"{p.get('original_train_shots', 'N/A')}",
            f"- Antigo teste incorporado: "
            f"{p.get('former_test_shots_added', 'N/A')}",
            f"- Referências históricas válidas: "
            f"{p.get('usable_historical_probabilities', 'N/A')}",
            f"- Remates iniciais sem OOF: "
            f"{p.get('warmup_shots_without_oof', 'N/A')}",
            f"- Jogadores: "
            f"{p.get('players_in_prepared_history', 'N/A')}",
            "",
        ])
    else:
        lines.extend([
            "Ficheiro profile_metrics.json "
            "não encontrado.",
            "",
        ])

    lines.extend([
        "A cobertura corresponde ao conjunto "
        "M6 atualmente preparado, não "
        "necessariamente ao arquivo "
        "Wyscout integral.",
        "",
        "## 3. Avaliação preditiva original",
        "",
        md_table(
            [
                "Modelo",
                "Brier",
                "Log Loss",
                "AUC",
            ],
            [
                [
                    row["model"],
                    fmt(row["brier"], 6),
                    fmt(row["log_loss"], 6),
                    fmt(row["auc"], 6),
                ]
                for row in ORIGINAL_PERFORMANCE
            ],
        ),
        "",
        "Estes valores pertencem à avaliação "
        "cronológica anterior. O M6-Profile "
        "atual já utiliza o antigo teste "
        "para construir os perfis e, por isso, "
        "não possui uma avaliação independente "
        "nesse mesmo conjunto.",
        "",
        "## 4. Zonas de Perigo Máximo",
        "",
    ])

    zone_rows = []

    for row in zones:
        if not row["zone_identified"]:
            continue

        zone_rows.append([
            row["player_name"],
            FINISH_LABELS.get(
                row["finish_type"],
                row["finish_type"],
            ),
            row["eligible_shots_inside"],
            row["eligible_goals_inside"],
            fmt(
                row["eligible_xg_inside"]
            ),
            fmt(
                row["goals_minus_xg"]
            ),
            (
                fmt(row["goals_per_xg"], 2)
                if row["goals_per_xg"] is not None
                else "N/A"
            ),
        ])

    lines.extend([
        md_table(
            [
                "Jogador",
                "Finalização",
                "Remates OOF",
                "Golos",
                "xG",
                "G − xG",
                "G/xG",
            ],
            zone_rows,
        ),
        "",
        "As zonas foram selecionadas com "
        "base nos próprios resultados históricos. "
        "Os valores positivos de golos menos xG "
        "são descritivos, não evidência "
        "de superioridade futura.",
        "",
        "As contagens OOF são diferentes das "
        "contagens brutas: os remates do "
        "período inicial sem previsão OOF "
        "não entram no cálculo G − xG.",
        "",
        "## 5. Estabilidade temporal",
        "",
    ])

    temporal_rows = []

    for row in temporal:
        if not (
            row["old_zone"]
            or row["current_zone"]
        ):
            continue

        status = (
            "Ambas"
            if (
                row["old_zone"]
                and row["current_zone"]
            )
            else (
                "Apenas atual"
                if row["current_zone"]
                else "Apenas antiga"
            )
        )

        temporal_rows.append([
            row["player_name"],
            FINISH_LABELS.get(
                row["finish_type"],
                row["finish_type"],
            ),
            status,
            fmt(row["iou"]),
            row["future_inside_shots"],
            row["future_inside_goals"],
            fmt(
                row["brier_difference"],
                6,
            ),
        ])

    lines.extend([
        md_table(
            [
                "Jogador",
                "Finalização",
                "Existência",
                "IoU",
                "Remates posteriores",
                "Golos",
                "Δ Brier",
            ],
            temporal_rows,
        ),
        "",
        "IoU elevado indica maior "
        "sobreposição espacial entre "
        "as duas versões.",
        "",
        "IoU = 0 quando existe zona apenas "
        "numa das versões. Quando não existe "
        "zona em nenhuma versão, o indicador "
        "não é definido.",
        "",
        "Um Δ Brier negativo favorece "
        "o perfil antigo; um valor positivo "
        "favorece o modelo global antigo.",
        "",
    ])

    lines.extend([
        "## 6. Avaliação retrospetiva agregada",
        "",
    ])

    if future_aggregate:
        a = future_aggregate

        lines.extend([
            f"- Remates posteriores em zonas "
            f"antigas: **{a['shots']}**",
            f"- Golos observados: "
            f"**{a['goals']}**",
            f"- xG Global antigo: "
            f"**{fmt(a['global_xg'])}**",
            f"- xG Profile antigo: "
            f"**{fmt(a['profile_xg'])}**",
            f"- Brier Global: "
            f"**{fmt(a['global_brier'], 6)}**",
            f"- Brier Profile: "
            f"**{fmt(a['profile_brier'], 6)}**",
            f"- Diferença Brier: "
            f"**{fmt(a['brier_difference'], 6)}**",
            "",
            "O Brier agregado é calculado "
            "ao nível dos remates, não pela "
            "média simples dos Briers "
            "das zonas.",
            "",
        ])
    else:
        lines.extend([
            "Não foram encontrados remates "
            "posteriores dentro de zonas "
            "antigas para agregar.",
            "",
        ])

    lines.extend([
        "## 7. Limitações metodológicas",
        "",
        "1. As zonas foram definidas usando "
        "resultados históricos e não "
        "constituem validação independente.",
        "",
        "2. O M6-Profile atual incorpora "
        "os remates do antigo teste.",
        "",
        "3. A análise temporal é retrospetiva; "
        "esse período já foi examinado "
        "durante o desenvolvimento.",
        "",
        "4. A comparação temporal altera "
        "simultaneamente o modelo global "
        "e os ajustes individuais.",
        "",
        "5. As correções espaciais utilizam "
        "bandwidth de 6 m e raio máximo "
        "de 18 m.",
        "",
        "6. O suporte de uma zona pode "
        "incluir remates fora do contorno.",
        "",
        "7. A categoria cabeça/outra "
        "não corresponde exclusivamente "
        "a cabeceamentos.",
        "",
        "8. As métricas preditivas originais "
        "não devem ser apresentadas como "
        "avaliação do modelo final "
        "treinado com todos os dados.",
        "",
        "## 8. Conclusão",
        "",
        "O M6-Profile permite representar "
        "a periculosidade individual "
        "por posição e tipo de finalização, "
        "complementando o xG básico "
        "do M6-Global.",
        "",
        "A estabilidade espacial varia "
        "entre jogadores e tipos de remate. "
        "Algumas regiões persistem após "
        "a atualização do histórico, "
        "enquanto outras surgem ou "
        "se expandem significativamente.",
        "",
        "A existência de zonas estáveis "
        "não demonstra, por si só, "
        "melhoria preditiva ou uma "
        "capacidade individual permanente.",
        "",
    ])

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics = load_profile_metrics()

    zones, audit_sources = (
        consolidate_zone_audits()
    )

    temporal, temporal_source = (
        consolidate_temporal()
    )

    aggregate = (
        aggregate_future_shots()
    )

    inventory = []

    source_files = [
        RESULTS
        / "profile/profile_metrics.json",
        temporal_source,
        TEMPORAL
        / "temporal_future_shots.csv",
        *audit_sources,
    ]

    for path in source_files:
        inventory.append({
            "source": str(
                path.relative_to(ROOT)
            ),
            "exists": path.is_file(),
            "size_bytes": (
                path.stat().st_size
                if path.is_file()
                else 0
            ),
        })

    write_csv(
        OUTPUT
        / "m6_original_performance.csv",
        ORIGINAL_PERFORMANCE,
    )

    write_csv(
        OUTPUT
        / "m6_zone_efficiency.csv",
        zones,
    )

    write_csv(
        OUTPUT
        / "m6_temporal_stability.csv",
        temporal,
    )

    write_csv(
        OUTPUT
        / "m6_source_inventory.csv",
        inventory,
    )

    report = build_report(
        metrics,
        zones,
        temporal,
        aggregate,
    )

    (
        OUTPUT / "m6_final_report.md"
    ).write_text(
        report + "\n",
        encoding="utf-8",
    )

    (
        OUTPUT / "m6_final_report.txt"
    ).write_text(
        report + "\n",
        encoding="utf-8",
    )

    print(
        "===== M6 CONSOLIDATION ====="
    )

    print(
        f"Audited zone records: {len(zones)}"
    )

    print(
        f"Temporal stability records: "
        f"{len(temporal)}"
    )

    if aggregate:
        print(
            "Retrospective future shots:",
            aggregate["shots"],
        )

        print(
            "Aggregated Brier difference:",
            f"{aggregate['brier_difference']:+.6f}",
        )

    print(
        "\nGenerated files:"
    )

    for path in sorted(
        OUTPUT.iterdir()
    ):
        print(
            path.relative_to(ROOT)
        )


if __name__ == "__main__":
    main()
