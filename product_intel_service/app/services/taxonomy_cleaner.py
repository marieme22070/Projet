"""
Suggestions de fusion de libellés de catégories (doublons / quasi-doublons).
Utilisé par scripts d’optimisation du jeu Excel ; pas de mutation automatique du runtime.
"""

from __future__ import annotations

from collections import defaultdict

from rapidfuzz import fuzz, utils


def suggest_category_merge_groups(
    labels: list[str],
    *,
    score_cutoff: int = 88,
) -> list[list[str]]:
    """
    Regroupe les libellés dont la similarité token_sort_ratio dépasse le seuil.
    Retourne une liste de composantes connexes (chaque groupe est une liste de chaînes).
    """
    n = len(labels)
    if n <= 1:
        return [[x] for x in labels] if labels else []

    def norm(s: str) -> str:
        return utils.default_process(s or "")

    adj: dict[int, set[int]] = defaultdict(set)
    norms = [norm(x) for x in labels]
    for i in range(n):
        for j in range(i + 1, n):
            if fuzz.token_sort_ratio(norms[i], norms[j]) >= score_cutoff:
                adj[i].add(j)
                adj[j].add(i)

    seen: set[int] = set()
    groups: list[list[str]] = []
    for i in range(n):
        if i in seen:
            continue
        stack = [i]
        comp: set[int] = set()
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            for v in adj[u]:
                if v not in comp:
                    stack.append(v)
        seen |= comp
        groups.append([labels[k] for k in sorted(comp)])
    return groups
