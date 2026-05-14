# Projet AI — Catalogue & intelligence produit

Ce dossier regroupe les **scripts de préparation de données** et le **microservice FastAPI** utilisés pour la classification taxonomique, la liaison fournisseur → catalogue, l’extraction d’attributs et la détection de doublons.

```
ai/
  README.md                      ← ce fichier
  clean_dataset.py               ← nettoyage Excel (Mauritanie)
  dataset_mauritanie_ML_ready.xlsx
  product_intel_service/         ← API Python (détail ci-dessous)
```

---

## 1. Script `clean_dataset.py`

**Objectif** : à partir d’un fichier Excel (`dataset_mauritanie_ML_ready.xlsx`), produire un jeu de données plus propre pour l’entraînement ou l’analyse.

**Étapes principales** :

1. **Normalisation** des libellés (minuscules, trim, translittération avec `unidecode`).
2. **Suppression des doublons exacts** sur le nom normalisé.
3. **Détection de quasi-doublons** : embeddings `SentenceTransformer("all-MiniLM-L6-v2")` + matrice de similarité cosinus ; seuil **0,90** pour regrouper les lignes très proches.
4. **Fusion** : dans chaque groupe, conservation de la ligne la plus complète (tri par longueur de description).
5. **Cohérence catégorie / sous-catégorie** : pour chaque sous-catégorie, une seule catégorie majoritaire est imposée.
6. **Export** : `dataset_clean_final.xlsx` avec une colonne `is_cleaned`.

**Exécution** (depuis le dossier `ai/`, avec les dépendances installées : `pandas`, `openpyxl`, `unidecode`, `sentence-transformers`, `scikit-learn`, etc.) :

```powershell
cd C:\Users\PC\Documents\dev\ai
python clean_dataset.py
```

Adapter le nom du fichier source dans le script si besoin.

---

## 2. Microservice `product_intel_service`

Service **FastAPI** (Python **3.11+** recommandé, le dépôt peut tourner en 3.12) : import intelligent, **matching** texte sémantique + règles métier, **classifieurs** ML (TF-IDF + modèles par profil), **mémoire** des corrections, **feedback**, **brouillons** (`drafts`), opérations **`/ops`** (entraînement, registre de modèles).

### 2.1 Architecture

| Couche | Rôle |
|--------|------|
| **`app/api/`** | Routes HTTP, validation Pydantic, codes d’erreur homogènes. |
| **`app/services/`** | Normalisation, features, entraînement / inférence, embeddings, liaison, doublons, mémoire, brouillons. |
| **`app/repositories/`** | Catalogue **local** (JSON + fichiers binaires) ; **`PgVectorRepository`** pour une future persistance PostgreSQL/pgvector. |
| **`app/schemas/`** | Modèles de requête/réponse. |
| **`app/config.py`** | Tous les paramètres via variables d’environnement préfixées **`PRODUCT_INTEL_`**. |
| **`artifacts/`** | Modèles `.joblib`, embeddings `.npz`, index FAISS optionnel, JSON (drafts, duplicates, mémoire). |

### 2.2 Données attendues

Par défaut, **`PRODUCT_INTEL_DATA_DIR`** (via `data_dir` dans la config) pointe vers le **dossier parent** du microservice (souvent `.../ai/`), avec notamment :

- `categories.json`
- `subcategories.json`
- `products.json`

**Mode autonome Excel** : si les JSON manquent, le service peut s’appuyer sur un fichier **`catalogue_ai_dataset_final.xlsx`** à la racine de `product_intel_service` (ou chemin défini par `PRODUCT_INTEL_CATALOGUE_EXCEL_PATH` / `PRODUCT_INTEL_TRAIN_DATASET_PATH` pour un `.xlsx`).

Jeu d’entraînement optionnel : `products_v3_cleaned_for_training.json` (ou chemin `PRODUCT_INTEL_TRAIN_DATASET_PATH`).

### 2.3 Installation (Windows / PowerShell)

```powershell
cd C:\Users\PC\Documents\dev\ai\product_intel_service
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Au premier chargement, **Sentence Transformers** télécharge le modèle d’embedding configuré (par défaut **`sentence-transformers/all-MiniLM-L6-v2`**, 384 dimensions, léger et multilingue raisonnable dont le français).

### 2.4 Scripts utiles (`product_intel_service/scripts/`)

| Script | Usage |
|--------|--------|
| `train_classifier.py` | Entraîne les pipelines catégorie / sous-catégorie (artefacts dans `artifacts/models/`). |
| `build_catalog_embeddings.py` | Construit les embeddings du catalogue (`catalog_embeddings.npz`, métadonnées, index FAISS si activé). |
| `run_duplicate_detection.py` | Lance la détection de doublons en CLI (même logique qu’une partie de l’API). |
| `train_hierarchy_catalogue.py` | Bundle classifieur hiérarchique (pour `/predict-category` si présent). |
| `train_catalogue_xlsx.py` / `train_mauritanie_dataset.py` / `train_cleaned_dataset.py` | Variantes d’entraînement selon la source de données. |
| `run_full_evaluation.py`, `evaluate_models.py`, `evaluate_link.py`, `show_eval_report.py` | Évaluation / rapports. |
| `optimize_catalogue_taxonomy.py`, `reset_for_fresh_import.py` | Outils catalogue / reset. |

Exemple après activation du venv :

```powershell
$env:PYTHONPATH="."
python scripts\train_classifier.py
python scripts\build_catalog_embeddings.py
```

Sorties typiques :

- `artifacts/models/category_pipeline.joblib`
- `artifacts/models/subcategory_pipeline.joblib`
- `artifacts/models/model_registry.json` (versions, rollback)
- `artifacts/embeddings/catalog_embeddings.npz`
- `artifacts/embeddings/catalog_meta.joblib`
- `artifacts/embeddings/catalog_faiss.index` (si FAISS activé)

### 2.5 Lancer l’API

Port par défaut **8001** (pour laisser 8000 à une admin Laravel ou autre).

```powershell
cd C:\Users\PC\Documents\dev\ai\product_intel_service
$env:PYTHONPATH="."
python -m app.main
```

Ou explicitement :

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

Documentation interactive : **http://127.0.0.1:8001/docs**

### 2.6 Seuils métier (rappel)

Ces valeurs sont **configurables** ; les défauts sont dans `app/config.py`.

| Domaine | Comportement typique |
|--------|------------------------|
| **Liaison** (`/link`) | Score ≥ **0,90** → `auto_link` ; entre **0,60** et **0,89** → `audit` ; en dessous → `draft` (selon logique dynamique + gap top1/top2). |
| **Classification** | Seuils documentés pour l’orchestration côté client : cat. / sous-cat. « auto » vers **0,80**, présélection vers **0,50**. |
| **Doublons** | Similarité cosinus élevée sur embeddings (seuil par défaut **0,90** dans la config récente). |

Les endpoints renvoient les **scores** ; l’application cliente (ex. Laravel) peut appliquer strictement ces seuils.

### 2.7 Liste des endpoints HTTP

| Méthode | Chemin | Description |
|--------|--------|-------------|
| GET | `/health` | Santé du service. |
| POST | `/vectorize` | Embeddings bruts pour une liste de textes. |
| POST | `/classify` | Prédiction catégorie + sous-catégorie (ML + options hybrides / mots-clés catalogue). |
| POST | `/predict-category` | Prédiction via classifieur **hiérarchique** (si bundle entraîné et chargé). |
| POST | `/link` | Matching produit fournisseur → catalogue (décision + candidats). |
| POST | `/decide-link` | Variante de décision de liaison (corps adapté au schéma). |
| GET | `/drafts` | Liste des brouillons (si activé). |
| POST | `/drafts/validate` | Valider un brouillon. |
| POST | `/drafts/reject` | Rejeter un brouillon. |
| DELETE | `/drafts` | Suppression / purge selon implémentation. |
| POST | `/feedback/classification` | Retour utilisateur sur une classification. |
| POST | `/feedback/classification/batch` | Idem en lot. |
| POST | `/feedback/link` | Retour sur une liaison. |
| POST | `/feedback/link/batch` | Idem en lot. |
| POST | `/feedback/pending/validate` | Validation des retours en attente. |
| POST | `/ops/train/incremental` | Réentraînement incrémental (mémoire + feedback validé). |
| POST | `/ops/train/full` | Réentraînement complet. |
| POST | `/ops/model/reload` | Recharge le modèle courant depuis le disque. |
| GET | `/ops/model/status` | Statut du classifieur chargé. |
| GET | `/ops/model/registry` | Registre des versions de modèles. |
| POST | `/ops/model/rollback` | Revenir à une version (`target_version`). |
| POST | `/extract-attributes` | Extraction d’attributs (regex / heuristiques sur nom + description). |
| POST | `/duplicates/run` | Détection de doublons globale (artefacts JSON). |
| POST | `/articles/auto-link` | Auto-liaison côté « article ». |
| POST | `/articles/batch-reindex` | Réindexation par lot. |
| POST | `/clustering/run` | Clustering (si activé dans la config). |

Les préfixes réels sont ceux définis dans chaque routeur ; **`/ops`** est sous-préfixé (`/ops/train/full`, etc.).

### 2.8 Tests

```powershell
cd C:\Users\PC\Documents\dev\ai\product_intel_service
$env:PYTHONPATH="."
pytest tests -q
```

### 2.9 Variables d’environnement (sélection)

Toutes sont préfixées par **`PRODUCT_INTEL_`** (voir `app/config.py` pour la liste exhaustive).

| Variable | Effet |
|----------|--------|
| `PRODUCT_INTEL_DATA_DIR` | Répertoire des JSON catalogue (`categories`, `subcategories`, `products`). |
| `PRODUCT_INTEL_ARTIFACTS_DIR` | Racine des artefacts (modèles, embeddings, mémoire). |
| `PRODUCT_INTEL_SENTENCE_TRANSFORMER_MODEL` / `PRODUCT_INTEL_EMBEDDING_MODEL_NAME` | Modèle d’embedding Sentence Transformers. |
| `PRODUCT_INTEL_ENABLE_FAISS` / `PRODUCT_INTEL_PERSIST_FAISS_INDEX` | Accélération recherche ANN + persistance index. |
| `PRODUCT_INTEL_LINK_AUTO_THRESHOLD`, `PRODUCT_INTEL_LINK_AUDIT_THRESHOLD` | Seuils de liaison. |
| `PRODUCT_INTEL_LOG_LEVEL` | Niveau de logs (`DEBUG`, `INFO`, …). |
| `PRODUCT_INTEL_STORAGE_BACKEND` | `local` ou `pgvector` (pgvector : intégration base à finaliser côté déploiement). |
| `PRODUCT_INTEL_DATABASE_URL` | Connexion PostgreSQL si usage futur de pgvector. |

Fichier optionnel **`.env`** à la racine de `product_intel_service` (chargé par `pydantic-settings`).

### 2.10 Intégration avec une application (ex. Laravel)

- Appeler le service en **HTTP/JSON** depuis le backend ou une queue.
- Respecter les schémas Pydantic (documentés dans `/docs` ou `app/schemas/`).
- Pour **pgvector** : compléter les requêtes dans `PgVectorRepository` et basculer `STORAGE_BACKEND` quand la table et l’extension sont prêtes.

### 2.11 Performances

- L’entraînement ML sur des dizaines de milliers de lignes peut prendre **plusieurs minutes** selon le CPU et le profil (`train_profile`: `fast` vs `full`).
- Le **premier téléchargement** du modèle d’embedding peut être long ; les appels suivants sont beaucoup plus rapides.

---

## 3. Fichiers de données (racine `ai/`)

- **`dataset_mauritanie_ML_ready.xlsx`** : entrée typique pour `clean_dataset.py`.
- **`product_intel_service/catalogue_ai_dataset_final.xlsx`** : exemple de catalogue / taxonomie pour le mode Excel du service (si présent).

---

## 4. Résumé

| Composant | Rôle |
|-----------|------|
| **`clean_dataset.py`** | Nettoyage et dédoublonnage sémantique d’un Excel Mauritanie → `dataset_clean_final.xlsx`. |
| **`product_intel_service`** | API de **classification**, **liaison**, **extraction**, **doublons**, **feedback**, **ops** ML, avec artefacts locaux et option FAISS. |

Pour toute évolution des routes ou des seuils, se référer au code dans **`product_intel_service/app/`** et à la page **Swagger** `/docs` une fois le service démarré.
