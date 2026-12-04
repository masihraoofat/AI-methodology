"""Partie 2 — Démonstration : décider l'installabilité par résolution.

    python3 main_resolution.py
"""
from packages import install_clauses, load_instance
from resolution import is_satisfiable

if __name__ == "__main__":
    print("== Exemple Opium ==")
    for installed, target in [(["z"], "a"), (["z", "e"], "a"), ([], "c")]:
        ok = is_satisfiable(install_clauses(installed, target))
        print("  installer %-2s depuis %-8s -> %s"
              % (target, str(set(installed) or "{}"), "installable" if ok else "IMPOSSIBLE"))

    print("== Instances fournies (difficulté croissante) ==")
    # instance_4 : ~100 paquets, test de passage à l'échelle.
    for i in (1, 2, 3, 4):
        inst = load_instance("instance_%d.txt" % i)
        ok = is_satisfiable(inst["clauses"])
        print("  instance_%d : installer %-8s -> %s"
              % (i, inst["target"], "installable" if ok else "IMPOSSIBLE"))
