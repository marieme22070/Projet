"""
Remet à zéro l’état local du Product Intelligence Service pour un nouvel import « propre ».

Ce service ne parle pas à une base SQL : les données vivent sous ``artifacts/`` (mémoire, brouillons,
modèles joblib, embeddings FAISS). Après reset des modèles, il faut **ré‑entraîner** :

  python scripts/train_catalogue_xlsx.py

La date « Créé le » dans une admin Django (port 8000) ne vient pas de ce dépôt : pour des lignes
avec la date du jour, il faut purger / réimporter côté application métier ou mettre à jour le champ
``created_at`` lors de l’import.

Usage (depuis ``product_intel_service``)::

  python scripts/reset_for_fresh_import.py --dry-run          # affiche seulement
  python scripts/reset_for_fresh_import.py --drafts-only      # brouillons uniquement
  python scripts/reset_for_fresh_import.py --state            # mémoire + brouillons + doublons
  python scripts/reset_for_fresh_import.py --state --vectors  # + embeddings / FAISS
  python scripts/reset_for_fresh_import.py --full             # + modèles (puis ré‑entraînement obligatoire)
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


def _setup_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def main() -> None:
    root = _setup_path()
    from app.config import settings

    parser = argparse.ArgumentParser(description="Reset artifacts pour nouvel import")
    parser.add_argument("--dry-run", action="store_true", help="N’écrit rien, affiche les actions")
    parser.add_argument("--state", action="store_true", help="Vider mémoire, feedbacks, brouillons, doublons")
    parser.add_argument("--vectors", action="store_true", help="Supprimer embeddings .npz / FAISS / métadonnées")
    parser.add_argument("--models", action="store_true", help="Supprimer pipelines catégorie / sous-catégorie")
    parser.add_argument("--full", action="store_true", help="Équivalent --state --vectors --models")
    parser.add_argument("--drafts-only", action="store_true", help="Vider uniquement drafts.json (brouillons)")
    parser.add_argument(
        "--backup",
        type=Path,
        default=None,
        help="Dossier optionnel : copie des fichiers supprimés/écrasés avant reset",
    )
    args = parser.parse_args()

    if not any((args.state, args.vectors, args.models, args.full, args.drafts_only)):
        parser.error("Précisez au moins --state, --vectors, --models, --full ou --drafts-only")

    if args.full:
        args.state = True
        args.vectors = True
        args.models = True

    backup_root: Path | None = None
    if args.backup:
        backup_root = args.backup.expanduser().resolve()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_root = backup_root / f"reset_backup_{stamp}"

    def doit(msg: str) -> None:
        print(msg, flush=True)

    def backup_if_needed(src: Path) -> None:
        if not backup_root or not src.is_file():
            return
        try:
            rel = src.relative_to(settings.artifacts_dir)
        except ValueError:
            rel = Path(src.name)
        dest = backup_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        doit(f"  backup: {src} -> {dest}")

    def write_empty_array(path: Path) -> None:
        if args.dry_run:
            doit(f"  [dry-run] écrire [] -> {path}")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            backup_if_needed(path)
        path.write_text("[]", encoding="utf-8")
        doit(f"  vidé: {path}")

    def unlink_file(path: Path) -> None:
        if not path.is_file():
            doit(f"  (absent) {path}")
            return
        if args.dry_run:
            doit(f"  [dry-run] supprimer {path}")
            return
        backup_if_needed(path)
        path.unlink()
        doit(f"  supprimé: {path}")

    doit(f"Artifacts: {settings.artifacts_dir}")
    if backup_root:
        doit(f"Backup: {backup_root}")

    if args.drafts_only:
        doit("-- Brouillons uniquement (drafts.json)")
        write_empty_array(settings.drafts_path)

    if args.state:
        doit("-- État (mémoire, brouillons, doublons)")
        write_empty_array(settings.classification_memory_path)
        write_empty_array(settings.link_memory_path)
        write_empty_array(settings.pending_feedback_path)
        write_empty_array(settings.validated_feedback_path)
        write_empty_array(settings.drafts_path)
        dup = settings.duplicates_path
        if dup.exists():
            write_empty_array(dup)
        else:
            doit(f"  (absent) {dup}")

    if args.vectors:
        doit("-- Vecteurs / FAISS")
        for p in (
            settings.embeddings_index_path,
            settings.embeddings_npy_path,
            settings.embeddings_metadata_json_path,
            settings.embedding_meta_path,
            settings.faiss_catalog_index_path,
        ):
            unlink_file(Path(p))

    if args.models:
        doit("-- Modèles (ré‑entraînement requis)")
        for p in (
            settings.category_model_path,
            settings.subcategory_model_path,
            settings.model_registry_path,
            settings.hierarchy_model_bundle_path,
        ):
            unlink_file(Path(p))

    if args.models and not args.dry_run:
        doit("")
        doit("IMPORTANT: lancez la ré‑entraînement, ex. :")
        doit(f"  cd {root}")
        doit("  python scripts/train_catalogue_xlsx.py")

    doit("")
    doit("Terminé.")


if __name__ == "__main__":
    main()
