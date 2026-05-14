"""
Lit artifacts/eval/metrics_latest.json et affiche le tableau de preuve + seuils 70 %.

Usage (cmd):
  set PYTHONPATH=.
  python scripts\\show_eval_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings


def _fmt(val: object) -> str:
    if val is None:
        return "*(absent)*"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, float)):
        return f"{float(val):.6f}"
    return str(val)


def main() -> None:
    path = settings.artifacts_dir / "eval" / "metrics_latest.json"
    if not path.exists():
        print(f"Fichier introuvable: {path}", file=sys.stderr)
        print("Lancez d'abord: python scripts\\run_full_evaluation.py", file=sys.stderr)
        sys.exit(1)

    report = json.loads(path.read_text(encoding="utf-8"))
    phase = report.get("phase", "?")
    t = report.get("metrics_table") or {}
    checks = report.get("threshold_checks") or {}

    err = report.get("error")
    is_skeleton = phase == "classification_pending" or len(t) == 0
    is_failed = phase == "classification_failed"
    if is_skeleton:
        print(
            "# ⚠ Rapport **incomplet** : l’évaluation s’est arrêtée avant `train_and_save` "
            "(fichier au stade « squelette » uniquement).\n"
            "# Relancez et **laissez tourner** jusqu’à voir `[eval] Métriques enregistrées`.\n"
            "# Astuce Windows : `set PRODUCT_INTEL_EVAL_SKIP_RF=1` pour aller plus vite.\n",
            file=sys.stderr,
        )
    if is_failed and err:
        print(f"# ⚠ Échec classification : {err}\n", file=sys.stderr)

    rows = [
        ("Accuracy catégorie", t.get("category_accuracy")),
        ("Macro F1 catégorie", t.get("category_f1_macro")),
        ("Weighted F1 catégorie", t.get("category_f1_weighted")),
        ("Top-3 catégorie", t.get("category_top3_accuracy")),
        ("Accuracy sous-catégorie", t.get("subcategory_accuracy")),
        ("Macro F1 sous-catégorie", t.get("subcategory_f1_macro")),
        ("Weighted F1 sous-catégorie", t.get("subcategory_f1_weighted")),
        ("Top-3 sous-catégorie", t.get("subcategory_top3_accuracy")),
        ("Hit@1 matching", t.get("matching_hit_at_1")),
        ("Hit@3 matching", t.get("matching_hit_at_3")),
        ("Hit@5 matching", t.get("matching_hit_at_5")),
        ("Précision auto_link", t.get("matching_precision_auto_link")),
        ("Taux audit", t.get("matching_rate_audit")),
        ("Taux draft", t.get("matching_rate_draft")),
    ]

    print(f"# Rapport généré: {report.get('generated_at', '?')}")
    print(f"# Phase finale: {phase}")
    if t.get("matching_mode"):
        print(f"# Mode matching: {t.get('matching_mode')}")
    print()
    print("| Métrique | Valeur |")
    print("|---|---:|")
    for name, val in rows:
        print(f"| {name} | {_fmt(val)} |")

    print()
    print("## Seuils 70 % (pré-calculés dans le JSON)")
    if not checks:
        print("*(aucun — rapport incomplet)*")
    else:
        for k, v in sorted(checks.items()):
            print(f"- **{k}** : {v}")

    link = report.get("linking") or {}
    if link.get("error"):
        print(f"\n⚠ Erreur linking: {link.get('error')}")

    if is_skeleton or is_failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
