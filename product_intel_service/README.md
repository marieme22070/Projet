# Microservice « Import & Liaison Intelligente des Articles »

Service FastAPI (Python 3.11) pour classification taxonomique, matching fournisseur → catalogue central, extraction d’attributs et détection de doublons (UMAP + HDBSCAN + cosinus).

## ÉTAPE 1 — Architecture

- **API** (`app/api/*`, `app/main.py`) : endpoints REST, validation Pydantic, gestion d’erreurs centralisée.
- **Services** (`app/services/*`) : normalisation multilingue, construction de texte + jetons manuels, entraînement / inférence scikit-learn, embeddings `sentence-transformers`, liaison avec re-ranking métier, doublons.
- **Repositories** (`app/repositories/*`) : mode **local** (fichiers JSON + `npz` + `joblib`) ; **pgvector** : interface prête (`PgVectorRepository`) pour intégration SQL ultérieure.
- **Config** (`app/config.py`) : chemins, seuils métier, hyperparamètres UMAP/HDBSCAN, variables d’environnement préfixées `PRODUCT_INTEL_`.

### Fichiers livrés (principaux)

```
product_intel_service/
  app/
    main.py
    config.py
    api/          (routes_health, vectorize, classify, link, extract, duplicates)
    core/         (logging, exceptions)
    schemas/
    services/
    repositories/
    models/
    utils/
  scripts/
    train_classifier.py
    build_catalog_embeddings.py
    run_duplicate_detection.py
  tests/
  artifacts/    (models + embeddings générés)
  requirements.txt
  README.md
```

## ÉTAPE 2 — Données attendues

Par défaut, `PRODUCT_INTEL_DATA_DIR` pointe vers le **dossier parent** du projet (ex. `...\Documents\ai\` où se trouvent déjà `categories.json`, `subcategories.json`, `products.json`).

Vous pouvez surcharger :

```powershell
$env:PRODUCT_INTEL_DATA_DIR="C:\chemin\vers\donnees"
```

## ÉTAPE 3 — Installation locale (Windows / PowerShell)

```powershell
cd C:\Users\PC\Documents\ai\product_intel_service
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note** : au premier appel, `sentence-transformers` télécharge le modèle `paraphrase-multilingual-mpnet-base-v2` (768 dimensions, multilingue ar/fr).

## ÉTAPE 4 — Entraînement classifieur & embeddings catalogue

Toujours avec le venv activé et la racine du projet comme répertoire courant :

```powershell
$env:PYTHONPATH="."
python scripts\train_classifier.py
python scripts\build_catalog_embeddings.py
```

Sorties :

- `artifacts/models/category_pipeline.joblib`
- `artifacts/models/subcategory_pipeline.joblib`
- `artifacts/embeddings/catalog_embeddings.npz`
- `artifacts/embeddings/catalog_meta.joblib`

Script doublons (CLI, même logique que l’endpoint) :

```powershell
python scripts\run_duplicate_detection.py
```

## ÉTAPE 5 — Lancer l’API

Port par défaut **8001** (laisse **8000** libre pour une admin Django ou autre).

```powershell
$env:PYTHONPATH="."
# Option A — lit PRODUCT_INTEL_API_HOST / PRODUCT_INTEL_API_PORT depuis .env ou l’environnement
python -m app.main

# Option B — explicite
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

OpenAPI : `http://127.0.0.1:8001/docs`

## ÉTAPE 6 — Seuils métier (rappel)

| Domaine | Règle |
|--------|--------|
| **Liaison** | ≥ 0,90 `auto_link` ; 0,60–0,89 `audit` ; < 0,60 `draft` |
| **Classification** (côté client / orchestration) | cat. ≥ 0,80 auto ; 0,50–0,79 pré-sélection ; < 0,50 suggestions. Idem sous-cat. avec 0,80 / 0,50 |
| **Doublons** | paires cosinus **≥ 0,88** sur embeddings catalogue |

Les endpoints `/classify` et `/link` renvoient les **scores** ; la décision automatique Laravel peut appliquer strictement ces seuils.

## Endpoints

| Méthode | Chemin | Description |
|--------|--------|-------------|
| GET | `/health` | Santé |
| POST | `/vectorize` | Embeddings bruts |
| POST | `/classify` | Catégorie + sous-catégorie |
| POST | `/link` | Matching fournisseur |
| POST | `/extract-attributes` | Regex / heuristiques |
| POST | `/duplicates/run` | Doublons globaux |

## Exemples `curl`

```bash
curl -s http://127.0.0.1:8001/health
```

```bash
curl -s -X POST http://127.0.0.1:8001/vectorize ^
  -H "Content-Type: application/json" ^
  -d "{\"texts\":[\"iPhone 14 pro 128 go\",\"ماء معدني 1.5 ل\"]}"
```

**Réponse typique `/vectorize`** (extrait) :

```json
{
  "vectors": [[0.012, "..."]],
  "dimension": 768
}
```

```bash
curl -s -X POST http://127.0.0.1:8001/classify ^
  -H "Content-Type: application/json" ^
  -d "{\"name\":\"iPhone 14 pro 128gb\",\"description\":\"smartphone\",\"name_fr\":\"iPhone 14 pro 128 Go\",\"description_fr\":\"\",\"pack_name\":\"\",\"predict_subcategory\":true}"
```

**Réponse typique `/classify`** :

```json
{
  "predicted_category_id": 35,
  "predicted_category_name": "Électronique",
  "category_confidence": 0.82,
  "predicted_subcategory_id": 80,
  "predicted_subcategory_name": "Téléphones",
  "subcategory_confidence": 0.76,
  "top_categories": [
    {"category_id": 35, "category_name": "Électronique", "score": 0.82}
  ],
  "top_subcategories": [
    {"subcategory_id": 80, "subcategory_name": "Téléphones", "category_id": 35, "score": 0.76}
  ]
}
```

```bash
curl -s -X POST http://127.0.0.1:8001/link ^
  -H "Content-Type: application/json" ^
  -d "{\"provider_product\":{\"name\":\"iphone 14 pro 128 gb\",\"description\":\"\",\"name_fr\":\"\",\"description_fr\":\"\",\"pack_name\":\"\",\"selling_price\":25000,\"supplier_name\":\"Demo\",\"supplier_code\":\"X1\"},\"top_k\":5}"
```

**Réponse typique `/link`** :

```json
{
  "decision": "auto_link",
  "best_match": {
    "product_id": 1474,
    "score": 0.94,
    "name": "iPhone 14 pro 128 gb",
    "category_id": 35,
    "subcategory_id": 80
  },
  "candidates": [],
  "thresholds": {"auto_link": 0.9, "audit": 0.6}
}
```

```bash
curl -s -X POST http://127.0.0.1:8001/extract-attributes ^
  -H "Content-Type: application/json" ^
  -d "{\"name\":\"Samsung Galaxy 256GB 8GB RAM noir\",\"description\":\"smartphone android\"}"
```

```bash
curl -s -X POST http://127.0.0.1:8001/duplicates/run
```

## Tests unitaires

```powershell
$env:PYTHONPATH="."
pytest tests -q
```

## Variables d’environnement (sélection)

| Variable | Effet |
|----------|--------|
| `PRODUCT_INTEL_DATA_DIR` | Dossier des JSON catalogue |
| `PRODUCT_INTEL_ARTIFACTS_DIR` | Dossier racine artefacts |
| `PRODUCT_INTEL_SENTENCE_TRANSFORMER_MODEL` | Autre modèle ST |
| `PRODUCT_INTEL_LOG_LEVEL` | `DEBUG`, `INFO`, … |

## Intégration Laravel (plus tard)

- Appeler ce service en HTTP/JSON depuis Laravel.
- Pour pgvector : implémenter la requête d’insertion / recherche dans `PgVectorRepository` et activer `PRODUCT_INTEL_STORAGE_BACKEND=pgvector` une fois la table et l’extension prêtes (non branché en V1).

## Mini jeu de tests sur vos données (ÉTAPE 6)

1. Après entraînement + embeddings, lancer l’API.
2. Tester `/classify` avec un titre **iPhone** existant dans `products.json` → catégorie **35** attendue fréquemment.
3. Tester `/link` avec le même libellé qu’un produit catalogue → `decision` souvent `auto_link` si score ≥ 0,90 après re-ranking.
4. Tester `/extract-attributes` sur `name_fr` contenant `100 ml` → attribut `volume`.
5. Lancer `/duplicates/run` : observez `clusters_found` et quelques `candidate_pairs` sur les iPhones quasi identiques.

---

**Conseil performance** : l’entraînement RandomForest + TF-IDF sur ~26k lignes peut prendre plusieurs minutes selon CPU ; les embeddings peuvent être longs au premier téléchargement du modèle.
