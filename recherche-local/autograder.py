"""Auto-evaluation locale - Construction d'un horaire academique.

Reproduit les criteres de correction d'INGInious pour que vous puissiez tester
votre solveur avant de le soumettre :

  - 4 instances (A, B, C, D) ;
  - une instance est validee si la solution est VALIDE, si le cout est
    <= au seuil, et si le solveur a repondu en <= 15 s ;
  - la mission est validee uniquement si LES 4 instances le sont.

La correction sur INGInious utilise une *seed cachee*. Votre algorithme etant
aleatoire, testez-le sur PLUSIEURS seeds pour vous assurer qu'il est robuste :

    python3 autograder.py                # 5 seeds (0..4)
    python3 autograder.py --seeds 10     # 10 seeds (0..9)
    python3 autograder.py --seed 42      # une seule seed precise

(INGInious accorde 5 s de tolerance, soit 20 s ; on teste ici sur les 15 s de
l'enonce pour rester du bon cote.)
"""
import argparse
import random
import time

from schedule import Schedule
from solver_advanced import solve

BUDGET = 15.0  # secondes par instance (enonce)
INSTANCES = [
    ("A", "instances/horaire_A_11_20.txt", 5),
    ("B", "instances/horaire_B_23_71.txt", 6),
    ("C", "instances/horaire_C_121_3960.txt", 25),
    ("D", "instances/horaire_D_645_13979.txt", 40),
]


def run_one(path, threshold, seed):
    sched = Schedule(path)
    random.seed(seed)
    t0 = time.time()
    try:
        sol = solve(sched)
    except Exception as e:
        return {"ok": False, "score": None, "time": time.time() - t0,
                "status": "ERREUR (%s)" % type(e).__name__}
    dt = time.time() - t0
    try:
        sched.verify_solution(sol)
    except Exception:
        return {"ok": False, "score": None, "time": dt, "status": "INVALIDE"}
    score = sched.get_n_creneaux(sol)
    if dt > BUDGET:
        return {"ok": False, "score": score, "time": dt,
                "status": "TROP LENT (%.1fs > %.0fs)" % (dt, BUDGET)}
    ok = score <= threshold
    return {"ok": ok, "score": score, "time": dt, "status": "OK" if ok else "KO"}


def main():
    parser = argparse.ArgumentParser(description="Auto-evaluation locale (criteres INGInious).")
    parser.add_argument("--seeds", type=int, default=5, help="nombre de seeds testees (0..N-1)")
    parser.add_argument("--seed", type=int, default=None, help="tester une seule seed precise")
    args = parser.parse_args()
    seeds = [args.seed] if args.seed is not None else list(range(args.seeds))

    print("=== Auto-evaluation locale (criteres INGInious) ===")
    print("Seeds testees:", seeds, "\n")

    per_instance_ok = {name: 0 for name, _, _ in INSTANCES}
    mission_ok = 0
    for seed in seeds:
        all_ok = True
        for name, path, threshold in INSTANCES:
            r = run_one(path, threshold, seed)
            all_ok = all_ok and r["ok"]
            if r["ok"]:
                per_instance_ok[name] += 1
            sc = "score=%s" % r["score"] if r["score"] is not None else ""
            print("  seed %-3s | %s (seuil <= %2s) | %-7s temps=%4.1fs -> %s"
                  % (seed, name, threshold, sc, r["time"], r["status"]))
        if all_ok:
            mission_ok += 1
        print("  seed %-3s | mission (4/4): %s\n" % (seed, "VALIDEE" if all_ok else "non validee"))

    n = len(seeds)
    print("=== Resume ===")
    print(" | ".join("%s: %d/%d" % (name, per_instance_ok[name], n) for name, _, _ in INSTANCES))
    print("Mission (4 instances) validee sur %d/%d seeds." % (mission_ok, n))
    if mission_ok < n:
        print("\nAttention: votre solveur n'est pas robuste sur toutes les seeds.")
        print("Sur INGInious, la seed est cachee : visez 4/4 sur TOUTES les seeds testees.")


if __name__ == "__main__":
    main()
