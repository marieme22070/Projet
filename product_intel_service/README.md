# Product Intelligence Service

Documentation **complète** du dossier `ai/` (script de nettoyage Excel, architecture, tous les endpoints, variables d’environnement, scripts) : **[../README.md](../README.md)**.

## Démarrage rapide

```powershell
cd product_intel_service
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="."
python scripts\train_classifier.py
python scripts\build_catalog_embeddings.py
python -m app.main
```

OpenAPI : **http://127.0.0.1:8001/docs**

## Exemple `curl`

```bash
curl -s http://127.0.0.1:8001/health
```

```bash
curl -s -X POST http://127.0.0.1:8001/classify -H "Content-Type: application/json" -d "{\"name\":\"iPhone 14 pro 128gb\",\"description\":\"smartphone\",\"name_fr\":\"\",\"description_fr\":\"\",\"pack_name\":\"\",\"predict_subcategory\":true}"
```

Les détails (liaison, feedback, `/ops`, seuils, données JSON/Excel) sont dans **[../README.md](../README.md)**.
