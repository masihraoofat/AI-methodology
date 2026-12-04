"""Partie 1 — Démonstration : transformer des règles de paquets en CNF.

    python3 main_cnf.py
"""
from logic import Var, Not, And, Or, Implies, Iff
from cnf import to_cnf

if __name__ == "__main__":
    # a=1, b=2, c=3, d=4, e=5
    #   a -> b et c        (a dépend de b et de c)
    #   c -> (d ou e)      (c dépend de d ou e)
    #   d -> non e         (d en conflit avec e)
    rules = And(
        Implies(Var(1), And(Var(2), Var(3))),
        Implies(Var(3), Or(Var(4), Var(5))),
        Implies(Var(4), Not(Var(5))),
    )
    for clause in to_cnf(rules):
        print(sorted(clause, key=abs))
