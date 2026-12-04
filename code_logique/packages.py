"""Encodage de l'exemple de distribution du papier Opium (fourni — ne pas modifier).

Paquets : a=1, b=2, c=3, d=4, e=5, f=6, g=7, y=8, z=9

Règles :
    a dépend de b, de c, de z          d en conflit avec e
    b dépend de d                       y dépend de z
    c dépend de (d ou e) et de (f ou g)
"""
PACKAGES = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "y": 8, "z": 9}


def distribution_clauses():
    """Clauses de Distrib(R) pour l'exemple (liste d'ensembles d'entiers signés)."""
    return [set(c) for c in (
        {-1, 2}, {-1, 3}, {-1, 9},   # a -> b, a -> c, a -> z
        {-2, 4},                      # b -> d
        {-3, 4, 5}, {-3, 6, 7},       # c -> (d|e), c -> (f|g)
        {-4, -5}, {-5, -4},           # conflit d-e
        {-8, 9},                      # y -> z
    )]


def install_clauses(installed, target):
    """CNF de la formule d'installation : Distrib(R) ∧ (paquets installés) ∧ cible.

    `installed` : liste de noms de paquets déjà présents ; `target` : nom du
    paquet à installer. Satisfiable ⟺ le paquet est installable.
    """
    clauses = distribution_clauses()
    for name in installed:
        clauses.append({PACKAGES[name]})
    clauses.append({PACKAGES[target]})
    return clauses


def load_instance(path):
    """Charge une instance décrite dans un fichier texte (voir instance_1.txt).

    Retourne un dict : ``clauses`` (CNF de la formule d'installation, liste
    d'ensembles d'entiers signés), ``target``, ``installed`` (noms) et
    ``names`` (id -> nom). Décider ``is_satisfiable(clauses)`` = décider si le
    paquet ``target`` est installable.
    """
    ids = {}

    def vid(name):
        if name not in ids:
            ids[name] = len(ids) + 1
        return ids[name]

    installed, target, clauses = [], None, []
    with open(path, encoding="latin-1") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            key, rest = line.split(":", 1)
            key, rest = key.strip().lower(), rest.strip()
            if key == "installed":
                installed = rest.split()
            elif key == "install":
                toks = rest.split()
                target = toks[0] if toks else None
            elif key == "depends":
                left, right = rest.split("->")
                p = left.strip()
                qs = [q.strip() for q in right.split("|")]
                clauses.append({-vid(p)} | {vid(q) for q in qs})
            elif key == "conflicts":
                a, b = rest.split()
                clauses.append({-vid(a), -vid(b)})
            else:
                raise ValueError("mot-cle inconnu dans l'instance : %r" % key)
    if target is None:
        raise ValueError("l'instance ne precise pas de paquet a installer (install:)")
    for name in installed:
        clauses.append({vid(name)})
    clauses.append({vid(target)})
    return {"clauses": clauses, "target": target, "installed": installed,
            "names": {v: k for k, v in ids.items()}}
