import pandas as pd
import numpy as np
from unidecode import unidecode
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# 1. NORMALISATION
# =========================
def normalize(text):
    if pd.isna(text):
        return ""
    text = text.lower().strip()
    text = unidecode(text)
    return text

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_excel("dataset_mauritanie_ML_ready.xlsx")

# Normalisation noms
df["normalized_name"] = df["Nom (FR)"].apply(normalize)

# =========================
# 3. SUPPRESSION DOUBLONS EXACTS
# =========================
df = df.drop_duplicates(subset=["normalized_name"])

# =========================
# 4. DETECTION QUASI-DOUBLONS (IA)
# =========================
model = SentenceTransformer("all-MiniLM-L6-v2")

names = df["normalized_name"].tolist()
embeddings = model.encode(names, show_progress_bar=True)

similarity_matrix = cosine_similarity(embeddings)

threshold = 0.90
groups = []
visited = set()

for i in range(len(names)):
    if i in visited:
        continue
    group = [i]
    for j in range(i + 1, len(names)):
        if similarity_matrix[i][j] > threshold:
            group.append(j)
            visited.add(j)
    visited.add(i)
    groups.append(group)

# =========================
# 5. FUSION DES QUASI-DOUBLONS
# =========================
clean_rows = []

for group in groups:
    rows = df.iloc[group]

    # garder la ligne la plus complète
    best_row = rows.sort_values(by=["Description"], ascending=False).iloc[0]

    clean_rows.append(best_row)

df_clean = pd.DataFrame(clean_rows)

# =========================
# 6. CORRECTION CATEGORIE
# =========================
# règle : 1 sous-catégorie → 1 seule catégorie

mapping = (
    df_clean.groupby("Sous-catégorie")["Catégorie"]
    .agg(lambda x: x.value_counts().index[0])
    .to_dict()
)

df_clean["Catégorie"] = df_clean["Sous-catégorie"].map(mapping)

# =========================
# 7. VALIDATION
# =========================
df_clean["is_cleaned"] = True

# =========================
# 8. EXPORT FINAL
# =========================
df_clean.to_excel("dataset_clean_final.xlsx", index=False)

print("✅ Dataset nettoyé généré : dataset_clean_final.xlsx")