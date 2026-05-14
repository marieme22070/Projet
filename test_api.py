import json
import requests

API_URL = "http://127.0.0.1:8000"

# charger ton fichier
with open("test2.json", "r", encoding="utf-8") as f:
    products = json.load(f)

correct_category = 0
correct_subcategory = 0
total = len(products)

print(f"Testing {total} produits...\n")

for p in products:
    payload = {
        "name": p["name"],
        "description": p.get("description", "")
    }

    try:
        res = requests.post(f"{API_URL}/classify", json=payload)
        data = res.json()

        pred_cat = data["predicted_category_id"]
        pred_sub = data["predicted_subcategory_id"]

        real_cat = p["category_id"]
        real_sub = p["subcategory_id"]

        ok_cat = pred_cat == real_cat
        ok_sub = pred_sub == real_sub

        if ok_cat:
            correct_category += 1
        if ok_sub:
            correct_subcategory += 1

        print(f"\nProduit: {p['name']}")
        print(f"Catégorie: {'✅' if ok_cat else '❌'} ({pred_cat} vs {real_cat})")
        print(f"Sous-cat: {'✅' if ok_sub else '❌'} ({pred_sub} vs {real_sub})")

    except Exception as e:
        print(f"Erreur sur {p['name']}: {e}")

print("\n========== RÉSULTATS ==========")
print(f"Accuracy catégorie: {correct_category/total:.2%}")
print(f"Accuracy sous-catégorie: {correct_subcategory/total:.2%}")