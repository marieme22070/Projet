"""
Évaluation complète :
1) classification (hold-out ; profil fast par défaut)
2) matching sur un échantillon : embeddings si disponibles, sinon repli TF‑IDF + re-ranking hybride.

Flags CLI (à placer avant tout import applicatif ; ici appliqués via ``_bootstrap_eval_argv``) :
  --mode fast|full   → PRODUCT_INTEL_TRAIN_PROFILE
  --fast / --full    → raccourcis profil
  --classification-only   → classification seule (pas de matching)
  --matching-only         → matching seul (reprend classification depuis metrics_latest.json)
  --reuse-models           → pas de train si joblibs à jour + métriques JSON exploitables

Le repli TF‑IDF permet d'obtenir des métriques lorsque SentenceTransformer ne charge pas (ex. mémoire virtuelle).
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _bootstrap_eval_argv() -> None:
    """Flags CLI → variables d'environnement avant ``from app.config import settings``."""
    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--mode" and i + 1 < len(argv):
            os.environ["PRODUCT_INTEL_TRAIN_PROFILE"] = argv[i + 1].strip().lower()
            i += 2
            continue
        if a == "--fast":
            os.environ["PRODUCT_INTEL_TRAIN_PROFILE"] = "fast"
        elif a == "--full":
            os.environ["PRODUCT_INTEL_TRAIN_PROFILE"] = "full"
        elif a in ("--classification-only", "--classify-only"):
            os.environ["PRODUCT_INTEL_EVAL_CLASSIFICATION_ONLY"] = "1"
        elif a == "--matching-only":
            os.environ["PRODUCT_INTEL_EVAL_MATCHING_ONLY"] = "1"
        elif a == "--reuse-models":
            os.environ["PRODUCT_INTEL_EVAL_REUSE_MODELS"] = "1"
        i += 1


_bootstrap_eval_argv()

from app.config import settings
from app.core.exceptions import ArtifactMissingError, ModelLoadError
from app.core.logging import get_logger
from app.repositories.local_catalog_repository import LocalCatalogRepository
from app.services.data_loader import DataLoader
from app.services.embedding_service import EmbeddingService
from app.services.feature_builder import build_normalized_text, build_text_for_embedding
from app.services.linker_service import LinkDecision, LinkerService, decide_link, hybrid_match_score
from app.services.training_service import train_and_save
from app.utils.eval_timing import Heartbeat, timed_phase

logger = get_logger(__name__)


def _provider_from_catalog_product(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": p.get("name"),
        "description": p.get("description"),
        "name_fr": p.get("name_fr"),
        "description_fr": p.get("description_fr"),
        "pack_name": p.get("pack_name"),
        "selling_price": p.get("selling_price"),
        "supplier_name": p.get("supplier_name"),
        "supplier_code": p.get("supplier_code"),
        "category_id": p.get("category_id"),
    }


def _aggregate_link_metrics(sample_ids: list[int], product_by_id: dict[int, dict[str, Any]], link_fn: Any, top_k: int = 5) -> dict[str, Any]:
    counts: dict[str, int] = {"auto_link": 0, "audit": 0, "draft": 0}
    auto_correct = 0
    auto_wrong = 0
    hit1 = 0
    hit3 = 0
    hit5 = 0
    n = len(sample_ids)
    print(f"[matching] boucle liaison START n_items={n} top_k={top_k}", flush=True)
    t_loop = time.perf_counter()

    for i, pid in enumerate(sample_ids):
        if i % 10 == 0 or i == n - 1:
            print(f"[matching] progression {i + 1}/{n} elapsed_s={time.perf_counter() - t_loop:.2f}", flush=True)
        p = product_by_id[pid]
        prov = _provider_from_catalog_product(p)
        dec = link_fn(prov, top_k)
        true_id = int(pid)
        candidate_ids = [int(c["product_id"]) for c in dec.candidates]
        best_id = int(dec.best_match["product_id"]) if dec.best_match else None

        counts[dec.decision] = counts.get(dec.decision, 0) + 1
        if true_id == best_id:
            hit1 += 1
        if true_id in candidate_ids[:3]:
            hit3 += 1
        if true_id in candidate_ids[:5]:
            hit5 += 1

        if dec.decision == "auto_link":
            if best_id == true_id:
                auto_correct += 1
            else:
                auto_wrong += 1

    total_auto = counts["auto_link"]
    precision_auto = (auto_correct / total_auto) if total_auto else None
    print(f"[matching] boucle liaison FIN n_items={n} durée_s={time.perf_counter() - t_loop:.2f}", flush=True)
    return {
        "sample_size": n,
        "counts_by_decision": counts,
        "auto_link_correct": auto_correct,
        "auto_link_wrong": auto_wrong,
        "precision_auto_link": precision_auto,
        "hit_at_1": hit1 / n if n else None,
        "hit_at_3": hit3 / n if n else None,
        "hit_at_5": hit5 / n if n else None,
        "rate_auto_link": counts["auto_link"] / n if n else None,
        "rate_audit": counts["audit"] / n if n else None,
        "rate_draft": counts["draft"] / n if n else None,
    }


def evaluate_linking_embeddings(sample_size: int, seed: int, product_by_id: dict[int, dict[str, Any]]) -> dict[str, Any]:
    print("[matching] phase DÉBUT (mode sentence-transformers + index cosinus)", flush=True)
    if not settings.embeddings_index_path.exists():
        raise ArtifactMissingError(
            f"Embeddings absents ({settings.embeddings_index_path}). "
            "Lancez: python scripts\\build_catalog_embeddings.py"
        )
    hb = Heartbeat("matching.embeddings_chargement", 30.0)
    hb.start()
    t0 = time.perf_counter()
    try:
        emb = EmbeddingService()
        repo = LocalCatalogRepository(emb)
        print("[matching] chargement produits catalogue (repo)…", flush=True)
        repo.load_products()
        print("[matching] chargement / calcul embeddings index…", flush=True)
        repo.ensure_embeddings()
    finally:
        hb.stop()
    print(f"[matching] index prêt durée_s={time.perf_counter() - t0:.2f}", flush=True)
    linker = LinkerService(repo, emb)

    all_ids = list(product_by_id.keys())
    sample_ids = all_ids if len(all_ids) <= sample_size else random.Random(seed).sample(all_ids, sample_size)
    print(f"[matching] échantillon produits_ids={len(sample_ids)} (plafond demandé={sample_size})", flush=True)

    class _Wrap:
        @staticmethod
        def link(prov: dict[str, Any], top_k: int) -> Any:
            return linker.link(prov, top_k)

    out = _aggregate_link_metrics(sample_ids, product_by_id, _Wrap.link, top_k=5) | {
        "mode": "sentence_transformers",
        "seed": seed,
    }
    print("[matching] phase FIN (mode sentence-transformers)", flush=True)
    return out


def evaluate_linking_tfidf_proxy(
    products: list[dict[str, Any]],
    product_by_id: dict[int, dict[str, Any]],
    sample_size: int,
    seed: int,
    top_k: int = 5,
) -> dict[str, Any]:
    """ANN TF‑IDF + re-scoring hybride (mêmes règles que l'API, base_cosine = cosinus TF‑IDF)."""
    rows: list[dict[str, Any]] = []
    for p in products:
        try:
            pid = int(p["product_id"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append(
            {
                "product_id": pid,
                "embed_text": build_text_for_embedding(p),
                "category_id": p.get("category_id"),
                "subcategory_id": p.get("subcategory_id"),
                "supplier_code": p.get("supplier_code"),
                "selling_price": p.get("selling_price"),
                "name": p.get("name") or p.get("name_fr"),
            }
        )
    if not rows:
        return {"mode": "tfidf_proxy", "error": "aucun produit", "seed": seed}

    corpus = [r["embed_text"] for r in rows]
    print(f"[matching] phase DÉBUT (proxy TF-IDF) corpus_n={len(corpus)}", flush=True)
    _fast = (
        settings.train_profile == "fast"
        or settings.train_fast
        or os.environ.get("PRODUCT_INTEL_TRAIN_FAST", "").lower() in ("1", "true", "yes")
    )
    _mf = settings.train_tfidf_fast_max_features if _fast else settings.train_tfidf_max_features
    vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_features=_mf,
        sublinear_tf=True,
    )
    hb = Heartbeat("matching.tfidf_corpus_fit_transform", 30.0)
    hb.start()
    t_tf = time.perf_counter()
    try:
        print("[matching] TF-IDF fit_transform (corpus catalogue) START", flush=True)
        X = normalize(vec.fit_transform(corpus), norm="l2", axis=1)
    finally:
        hb.stop()
    print(
        f"[matching] TF-IDF fit_transform END durée_s={time.perf_counter() - t_tf:.2f} matrix={X.shape}",
        flush=True,
    )
    row_by_i = {i: r for i, r in enumerate(rows)}

    all_ids = [r["product_id"] for r in rows]
    sample_ids = all_ids if len(all_ids) <= sample_size else random.Random(seed).sample(all_ids, sample_size)
    preselect = min(max(top_k * 12, 36), len(rows))

    def link_one(prov: dict[str, Any], tk: int) -> Any:
        t_embed = build_text_for_embedding(prov)
        t_norm = build_normalized_text(prov)
        q = normalize(vec.transform([t_embed]), norm="l2", axis=1)
        sims = (X @ q.T).toarray().ravel()
        if len(sims) > preselect:
            idxs = np.argpartition(-sims, preselect - 1)[:preselect]
        else:
            idxs = np.arange(len(sims))
        enriched: list[dict[str, Any]] = []
        for i in idxs:
            r = row_by_i[int(i)]
            base = float(sims[int(i)])
            cat = r.get("category_id")
            new_score = hybrid_match_score(
                t_norm,
                r["embed_text"],
                base,
                provider_cat=prov.get("category_id"),
                catalog_cat=int(cat) if cat is not None else None,
                provider_supplier_code=(str(prov["supplier_code"]) if prov.get("supplier_code") else None),
                catalog_supplier_code=(str(r["supplier_code"]) if r.get("supplier_code") else None),
                provider_price=float(prov["selling_price"]) if prov.get("selling_price") else None,
                catalog_price=float(r["selling_price"]) if r.get("selling_price") else None,
            )
            enriched.append(
                {
                    "product_id": int(r["product_id"]),
                    "score": new_score,
                    "name": r.get("name"),
                    "category_id": int(cat) if cat is not None else None,
                    "subcategory_id": int(r["subcategory_id"]) if r.get("subcategory_id") is not None else None,
                }
            )
        enriched.sort(key=lambda x: x["score"], reverse=True)
        candidates = enriched[:tk]
        best = candidates[0] if candidates else None
        best_score = float(best["score"]) if best else 0.0
        return LinkDecision(decision=decide_link(best_score), best_match=best, candidates=candidates)

    class _Wrap:
        @staticmethod
        def link(prov: dict[str, Any], tk: int) -> Any:
            return link_one(prov, tk)

    out = _aggregate_link_metrics(sample_ids, product_by_id, _Wrap.link, top_k=top_k) | {
        "mode": "tfidf_proxy",
        "seed": seed,
        "note": "Repli sans SentenceTransformer ; corrélation forte mais pas identique aux embeddings prod.",
    }
    print("[matching] phase FIN (proxy TF-IDF)", flush=True)
    return out


def _extract_classification_table(cat: dict[str, Any], sub: dict[str, Any]) -> dict[str, Any]:
    return {
        "category_accuracy": cat.get("accuracy"),
        "category_f1_macro": cat.get("f1_macro"),
        "category_f1_weighted": cat.get("f1_weighted"),
        "category_top3_accuracy": cat.get("top3_accuracy"),
        "subcategory_accuracy": sub.get("accuracy"),
        "subcategory_f1_macro": sub.get("f1_macro"),
        "subcategory_f1_weighted": sub.get("f1_weighted"),
        "subcategory_top3_accuracy": sub.get("top3_accuracy"),
    }


def _ge_threshold(x: Any, thr: float = 0.7) -> bool | None:
    if x is None:
        return None
    try:
        return float(x) >= thr
    except (TypeError, ValueError):
        return None


def _build_threshold_checks(table: dict[str, Any]) -> dict[str, Any]:
    """Indicateurs binaires pour la « preuve » 70 % (accuracy / F1 / hit@3)."""
    cat_ok = _ge_threshold(table.get("category_accuracy"), 0.7)
    sub_ok = _ge_threshold(table.get("subcategory_accuracy"), 0.7)
    # Matching : retrieval — on utilise hit@3 comme critère principal (robuste).
    match_ok = _ge_threshold(table.get("matching_hit_at_3"), 0.7)
    glo = None
    if cat_ok is not None and sub_ok is not None and match_ok is not None:
        glo = bool(cat_ok and sub_ok and match_ok)
    return {
        "category_accuracy_ge_0.70": cat_ok,
        "subcategory_accuracy_ge_0.70": sub_ok,
        "matching_hit_at_3_ge_0.70": match_ok,
        "global_all_three_ge_0.70": glo,
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, indent=2, ensure_ascii=False)
    t0 = time.perf_counter()
    print(f"[eval] écriture JSON START path={path} phase={report.get('phase')}", flush=True)
    path.write_text(raw, encoding="utf-8")
    print(
        f"[eval] écriture JSON END durée_s={time.perf_counter() - t0:.3f} octets={len(raw.encode('utf-8'))}",
        flush=True,
    )


def _eval_profile_fast() -> bool:
    return (
        settings.train_profile == "fast"
        or settings.train_fast
        or os.environ.get("PRODUCT_INTEL_TRAIN_FAST", "").lower() in ("1", "true", "yes")
    )


def _link_sample_size() -> int:
    raw = os.environ.get("PRODUCT_INTEL_EVAL_LINK_SAMPLE_SIZE")
    if raw:
        try:
            v = int(raw)
            if v > 0:
                return v
        except ValueError:
            pass
    return settings.eval_link_sample_size_fast if _eval_profile_fast() else settings.eval_link_sample_size


def _models_artifacts_fresh() -> bool:
    c, s, p = settings.category_model_path, settings.subcategory_model_path, settings.products_path
    if not c.exists() or not s.exists() or not p.exists():
        return False
    try:
        pt = p.stat().st_mtime
        return c.stat().st_mtime >= pt and s.stat().st_mtime >= pt
    except OSError:
        return False


def _load_train_result_from_report(path: Path) -> Any:
    from app.services.training_service import TrainingResult

    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    cls = d.get("classification") or {}
    if not cls.get("category") or not cls.get("subcategory"):
        return None
    return TrainingResult(
        category_metrics=cls["category"],
        subcategory_metrics=cls["subcategory"],
        cv_category=None,
        model_comparison=cls.get("model_comparison"),
    )


def main() -> None:
    os.environ.setdefault("PRODUCT_INTEL_EVAL_CONSOLE_LOG", "1")
    os.environ.setdefault("PRODUCT_INTEL_RF_N_ESTIMATORS", "120")
    os.environ.setdefault("PRODUCT_INTEL_SKLEARN_N_JOBS", "2")
    os.environ.setdefault("PRODUCT_INTEL_FEATURE_UNION_JOBS", "1")

    classification_only = os.environ.get("PRODUCT_INTEL_EVAL_CLASSIFICATION_ONLY") == "1"
    matching_only = os.environ.get("PRODUCT_INTEL_EVAL_MATCHING_ONLY") == "1"
    reuse_models = os.environ.get("PRODUCT_INTEL_EVAL_REUSE_MODELS") == "1"

    if classification_only and matching_only:
        print("[eval] erreur: ne pas combiner --classification-only et --matching-only", flush=True)
        raise SystemExit(2)

    link_n = _link_sample_size()
    print(
        f"[eval] démarrage profil_train={settings.train_profile} eval_rapide={_eval_profile_fast()} "
        f"link_sample={link_n} classification_only={classification_only} "
        f"matching_only={matching_only} reuse_models={reuse_models}",
        flush=True,
    )

    loader = DataLoader()
    print("[eval] catalogue chargé", flush=True)
    data = loader.load_all()
    product_by_id: dict[int, dict[str, Any]] = {}
    for p in data.products:
        try:
            product_by_id[int(p["product_id"])] = p
        except (KeyError, TypeError, ValueError):
            continue

    out_dir = settings.artifacts_dir / "eval"
    out_path = out_dir / "metrics_latest.json"
    eval_cfg = {
        "PRODUCT_INTEL_TRAIN_PROFILE": settings.train_profile,
        "PRODUCT_INTEL_TRAIN_HIERARCHICAL_SUBCATEGORY": str(settings.train_hierarchical_subcategory),
        "PRODUCT_INTEL_EVAL_MAX_PRODUCTS": os.environ.get("PRODUCT_INTEL_EVAL_MAX_PRODUCTS"),
        "PRODUCT_INTEL_RF_N_ESTIMATORS": os.environ.get("PRODUCT_INTEL_RF_N_ESTIMATORS"),
        "PRODUCT_INTEL_EVAL_SKIP_RF": os.environ.get("PRODUCT_INTEL_EVAL_SKIP_RF"),
        "PRODUCT_INTEL_FEATURE_UNION_JOBS": os.environ.get("PRODUCT_INTEL_FEATURE_UNION_JOBS"),
        "PRODUCT_INTEL_SKLEARN_N_JOBS": os.environ.get("PRODUCT_INTEL_SKLEARN_N_JOBS"),
        "PRODUCT_INTEL_EVAL_LINK_SAMPLE_SIZE": link_n,
        "PRODUCT_INTEL_EVAL_REUSE_MODELS": str(reuse_models),
    }
    base_report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "classification_pending",
        "eval_config": eval_cfg,
        "metrics_table": {},
        "threshold_checks": {},
        "classification": {},
        "linking": {"status": "pending"},
    }

    train_result: Any = None
    if matching_only:
        train_result = _load_train_result_from_report(out_path)
        if train_result is None:
            print(
                "[eval] matching-only: besoin d'un metrics_latest.json avec classification complète.",
                flush=True,
            )
            raise SystemExit(1)
        print("[eval] classification reprise depuis le rapport (pas de train_and_save)", flush=True)
    elif reuse_models and _models_artifacts_fresh():
        train_result = _load_train_result_from_report(out_path)
        if train_result is not None:
            print("[eval] skip train_and_save (joblibs à jour + métriques JSON réutilisées)", flush=True)
        else:
            print("[eval] reuse-models: rapport incomplet → entraînement en mémoire", flush=True)

    if train_result is None:
        _write_report(out_path, base_report)
        print(f"[eval] squelette écrit: {out_path}", flush=True)
        try:
            with timed_phase("classification (train_and_save)", heartbeat=True):
                train_result = train_and_save(
                    products=data.products,
                    subcategories=data.subcategories,
                    out_category=settings.category_model_path,
                    out_subcategory=settings.subcategory_model_path,
                    subcat_to_cat_path=settings.artifacts_dir / "models" / "subcategory_to_category.joblib",
                    save_artifacts=False,
                )
        except Exception as e:
            logger.exception("Échec pendant train_and_save")
            fail_report = {
                **base_report,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "phase": "classification_failed",
                "error": {"stage": "train_and_save", "type": type(e).__name__, "message": str(e)},
                "linking": {"status": "skipped"},
            }
            _write_report(out_path, fail_report)
            print(f"[eval] erreur classification enregistrée dans {out_path}", flush=True)
            raise

    table = _extract_classification_table(train_result.category_metrics, train_result.subcategory_metrics)
    table["matching_mode"] = None
    mid_report = {
        **base_report,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "classification_done",
        "eval_config": eval_cfg,
        "metrics_table": {**table},
        "threshold_checks": _build_threshold_checks(table),
        "classification": {
            "category": train_result.category_metrics,
            "subcategory": train_result.subcategory_metrics,
            "model_comparison": train_result.model_comparison,
        },
        "linking": {"status": "pending"},
    }
    _write_report(out_path, mid_report)
    print(f"[eval] classification enregistrée → {out_path}", flush=True)

    if classification_only:
        only = {
            **mid_report,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "phase": "classification_only",
            "linking": {"status": "skipped", "note": "--classification-only"},
        }
        _write_report(out_path, only)
        print(json.dumps(only, indent=2, ensure_ascii=False))
        print(f"\n[eval] Fin mode classification-only: {out_path}", flush=True)
        return

    link_result: dict[str, Any]
    try:
        with timed_phase("matching (échantillon + liaison)", heartbeat=True):
            link_result = evaluate_linking_embeddings(link_n, 42, product_by_id)
    except (ArtifactMissingError, ModelLoadError, OSError) as e:
        logger.warning("Matching embeddings indisponible (%s) → repli TF-IDF.", e)
        with timed_phase("matching (proxy TF-IDF)", heartbeat=True):
            link_result = evaluate_linking_tfidf_proxy(data.products, product_by_id, link_n, 42, top_k=5)
        link_result["fallback_reason"] = str(e)
    except Exception as e:  # pragma: no cover
        logger.exception("Matching: erreur inattendue")
        link_result = {"error": str(e), "mode": "error"}

    table.update(
        {
            "matching_hit_at_1": link_result.get("hit_at_1"),
            "matching_hit_at_3": link_result.get("hit_at_3"),
            "matching_hit_at_5": link_result.get("hit_at_5"),
            "matching_precision_auto_link": link_result.get("precision_auto_link"),
            "matching_rate_audit": link_result.get("rate_audit"),
            "matching_rate_draft": link_result.get("rate_draft"),
            "matching_mode": link_result.get("mode"),
        }
    )

    report = {
        **mid_report,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "complete",
        "metrics_table": table,
        "threshold_checks": _build_threshold_checks(table),
        "linking": link_result,
    }

    print("[eval] écriture JSON finale (rapport complet)…", flush=True)
    _write_report(out_path, report)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[eval] Métriques enregistrées (FIN): {out_path}", flush=True)


if __name__ == "__main__":
    main()
