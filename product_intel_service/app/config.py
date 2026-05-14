"""
Configuration centralisée du microservice (variables d'environnement + chemins par défaut).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    """Racine du package `product_intel_service` (dossier contenant `app/`)."""
    return Path(__file__).resolve().parent.parent


def _default_data_dir() -> Path:
    """
    Par défaut : dossier parent du projet (ex. `.../ai/` où se trouvent les JSON exportés).
    """
    return _default_project_root().parent


class Settings(BaseSettings):
    """Paramètres runtime et chemins vers données / artefacts."""

    model_config = SettingsConfigDict(
        env_prefix="PRODUCT_INTEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Product Intelligence Service"
    log_level: str = Field(default="INFO", description="Niveau de log root (DEBUG, INFO, ...)")
    # Lancement local (uvicorn) — surcharge : PRODUCT_INTEL_API_HOST, PRODUCT_INTEL_API_PORT
    api_host: str = "0.0.0.0"
    api_port: int = 8001

    data_dir: Path = Field(default_factory=_default_data_dir)
    categories_file: str = "categories.json"
    subcategories_file: str = "subcategories.json"
    products_file: str = "products.json"
    training_products_file: str = "products_v3_cleaned_for_training.json"
    train_dataset_path: str | None = None
    # Excel catalogue (ex. catalogue_ai_dataset_final.xlsx) — utilisé si categories.json absent
    catalogue_excel_path: str | None = None

    artifacts_dir: Path = Field(default_factory=lambda: _default_project_root() / "artifacts")

    # Modèles
    # all-MiniLM-L6-v2 : léger, rapide, multilingue raisonnable (dont FR) ; sentence-transformers recommandé.
    sentence_transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Si défini, surcharge l’alias historique (sinon `sentence_transformer_model`).
    embedding_model_name: str | None = None
    embedding_batch_size: int = 32
    enable_embeddings: bool = True
    # FAISS : désactivable pour forcer numpy ; persistance optionnelle (Windows OK, chemins pathlib).
    enable_faiss: bool = True
    persist_faiss_index: bool = True
    enable_clustering: bool = False
    enable_drafts: bool = True
    enable_ops: bool = True

    # Seuils métier liaison (fixes, compat clients / mémoire)
    link_auto_threshold: float = 0.90
    link_audit_threshold: float = 0.60
    # Seuils de base pour décision dynamique (gap top1-top2)
    link_auto_threshold_base: float = 0.90
    link_audit_threshold_base: float = 0.60
    link_min_top1_top2_gap: float = 0.08

    # Seuils classification (documentés / utilisables côté client)
    classify_category_auto: float = 0.80
    classify_category_presel: float = 0.50
    classify_subcategory_auto: float = 0.80
    classify_subcategory_presel: float = 0.50
    # Décision dynamique /classify (enrichissement réponse)
    enable_dynamic_thresholds: bool = True
    classify_high_confidence_threshold: float = 0.80
    classify_low_confidence_threshold: float = 0.45
    classify_min_top1_top2_gap: float = 0.10
    # Logs DEBUG détaillés sur /classify (top-5, validité taxonomie)
    enable_classification_debug_trace: bool = False
    # Une ligne INFO par prédiction : id, top-5 résumé, flags taxonomie / fuite titre produit
    enable_classification_validation_log: bool = True

    # Top-k affiché (inférence)
    enable_smart_topk: bool = True
    topk_size: int = Field(default=5, ge=1, le=30)
    # Catégorie « souple » pour sous-cat : 2e meilleure si proche du top1 (score >= top1 - epsilon)
    classify_soft_category_margin: float = 0.12

    # Mots-clés appris sur le catalogue Excel (hybride avec le ML)
    enable_catalog_keyword_engine: bool = True
    catalog_keyword_min_raw: float = 0.85
    catalog_keyword_min_margin: float = 0.35
    catalog_keyword_low_ml_confidence: float = 0.48
    # Répétitions du texte description dans le vecteur TF-IDF (priorité description)
    train_tfidf_description_repeat: int = Field(default=1, ge=0, le=4)

    # Poids de classes (SGD / RF hiérarchique)
    enable_class_weighting: bool = True
    class_weight_mode: Literal["balanced", "none"] = "balanced"
    compare_with_without_class_weight: bool = False

    # Doublons : embedding + analyse métier (duplicate_product_analyzer)
    duplicate_cosine_threshold: float = 0.90
    duplicate_merge_name_min: float = 0.82
    duplicate_variant_name_min: float = 0.48
    duplicate_category_mismatch_penalty: float = 0.38
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.0
    umap_n_components: int = 50
    hdbscan_min_cluster_size: int = 5
    hdbscan_min_samples: int = 3

    # Stockage vecteurs
    storage_backend: Literal["local", "pgvector"] = "local"

    # PostgreSQL / pgvector (optionnel)
    database_url: str | None = None
    pgvector_table: str = "product_embeddings"
    pgvector_dimensions: int | None = None  # si None, déduit du modèle

    # Entraînement
    train_test_size: float = 0.2
    train_random_state: int = 42
    # Profil : fast (défaut local) vs full (plus de features + RF optionnel)
    train_profile: Literal["fast", "full"] = "fast"
    # TF-IDF mot (1,3)-grams + char wb optionnel
    train_tfidf_max_features: int = 15_000  # profil full
    train_tfidf_fast_max_features: int = 8_000  # profil fast
    train_tfidf_max_df: float = 0.95
    train_tfidf_min_df_fast: int = 2
    train_tfidf_min_df_full: int = 1
    train_tfidf_char_ngrams: bool = True
    train_tfidf_char_max_features: int = 12_000
    train_tfidf_char_max_features_fast: int = 4_000
    # Catégorie seule : pas d’entraînement / pas d’inférence sous-catégorie (bundle « stub »)
    train_category_only: bool = False
    # Sous-catégorie : TF-IDF partagé + SGD par catégorie (beaucoup plus léger)
    train_hierarchical_subcategory: bool = True
    train_subcat_min_samples_per_category: int = 5
    min_subcategory_count: int = 10
    merge_rare_subcategories: bool = True
    train_compare_models: bool = False
    subcategory_model: Literal["auto", "sgd", "logreg"] = "auto"
    enable_calibration: bool = False
    train_enable_cv: bool = False
    # Compat : si True, équivalent à train_profile=fast (déprécié au profit de train_profile)
    train_fast: bool = False
    # Régression logistique (obsolète ; conservé pour compat .env)
    lr_max_iter: int = 2500
    lr_C: float = 4.0
    # RandomForest (baseline ; désactivé en profil fast)
    rf_n_estimators: int = 100
    rf_max_depth: int | None = None

    @property
    def categories_path(self) -> Path:
        return self.data_dir / self.categories_file

    @property
    def subcategories_path(self) -> Path:
        return self.data_dir / self.subcategories_file

    @property
    def products_path(self) -> Path:
        return self.data_dir / self.products_file

    @property
    def train_dataset_resolved_path(self) -> Path:
        if self.train_dataset_path:
            return Path(self.train_dataset_path)
        return self.data_dir / self.training_products_file

    @property
    def resolved_catalogue_excel_path(self) -> Path | None:
        """Fichier .xlsx pour mode autonome (taxonomie embarquée, sans JSON)."""
        if self.train_dataset_path:
            p = Path(self.train_dataset_path)
            if p.is_file() and p.suffix.lower() in (".xlsx", ".xls"):
                return p
        if self.catalogue_excel_path:
            p = Path(self.catalogue_excel_path)
            return p if p.is_file() else None
        p = _default_project_root() / "catalogue_ai_dataset_final.xlsx"
        return p if p.is_file() else None

    @property
    def category_model_path(self) -> Path:
        return self.artifacts_dir / "models" / "category_pipeline.joblib"

    @property
    def subcategory_model_path(self) -> Path:
        return self.artifacts_dir / "models" / "subcategory_pipeline.joblib"

    # Classification hiérarchique (parent → catégorie → sous-cat heuristique) + /predict-category
    hierarchy_synonyms_path: str | None = "hierarchy_synonyms.json"
    predict_category_low_confidence: float = 0.35
    hierarchy_tfidf_max_features: int = 25_000
    hierarchy_description_weight: int = 2

    @property
    def hierarchy_model_bundle_path(self) -> Path:
        return self.artifacts_dir / "models" / "hierarchy_product_bundle.joblib"

    @property
    def hierarchy_synonyms_file(self) -> Path | None:
        if not self.hierarchy_synonyms_path:
            return None
        p = self.artifacts_dir / self.hierarchy_synonyms_path
        return p if p.exists() else None

    @property
    def model_registry_path(self) -> Path:
        return self.artifacts_dir / "models" / "model_registry.json"

    @property
    def embeddings_index_path(self) -> Path:
        return self.artifacts_dir / "embeddings" / "catalog_embeddings.npz"

    @property
    def embeddings_npy_path(self) -> Path:
        return self.artifacts_dir / "embeddings" / "embeddings.npy"

    @property
    def embeddings_metadata_json_path(self) -> Path:
        return self.artifacts_dir / "embeddings" / "metadata.json"

    @property
    def embedding_meta_path(self) -> Path:
        return self.artifacts_dir / "embeddings" / "catalog_meta.joblib"

    @property
    def resolved_embedding_model(self) -> str:
        return (self.embedding_model_name or self.sentence_transformer_model).strip()

    @property
    def faiss_catalog_index_path(self) -> Path:
        return self.artifacts_dir / "embeddings" / "catalog_faiss.index"

    # Évaluation (scripts/run_full_evaluation.py)
    eval_link_sample_size: int = 50
    eval_link_sample_size_fast: int = 25

    # Mémoire des corrections (JSON local)
    memory_dir: Path = Field(default_factory=lambda: _default_project_root() / "artifacts" / "memory")
    memory_classification_file: str = "classification_memory.json"
    memory_link_file: str = "link_memory.json"
    memory_pending_feedback_file: str = "pending_feedback.json"
    memory_validated_feedback_file: str = "validated_feedback.json"
    memory_classify_fuzzy_min_score: int = 90  # 0–100 RapidFuzz (80 trop permissif sur l’arabe)
    memory_classify_min_query_chars: int = 6  # en dessous, pas de hit fuzzy mémoire
    memory_classify_fuzzy_min_token_overlap: float = 0.22  # Jaccard tokens lookup vs entrée mémoire
    memory_link_fuzzy_min_score: int = 90  # plus strict pour /link
    memory_upsert_min_score: int = 96
    memory_hit_confidence: float = 0.97  # confiance renvoyée quand hit mémoire (0–1)
    auto_retrain_min_validated_feedback_count: int = 20
    auto_retrain_cooldown_sec: int = 1800

    @property
    def classification_memory_path(self) -> Path:
        return self.memory_dir / self.memory_classification_file

    @property
    def link_memory_path(self) -> Path:
        return self.memory_dir / self.memory_link_file

    @property
    def pending_feedback_path(self) -> Path:
        return self.memory_dir / self.memory_pending_feedback_file

    @property
    def validated_feedback_path(self) -> Path:
        return self.memory_dir / self.memory_validated_feedback_file

    @property
    def drafts_path(self) -> Path:
        return self.artifacts_dir / "drafts.json"

    @property
    def duplicates_path(self) -> Path:
        return self.artifacts_dir / "duplicates.json"


settings = Settings()
