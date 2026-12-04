from logic import Var, Not, And, Or, Implies, Iff


def to_cnf(formula):
    """
    Transforme une formule propositionnelle en CNF.

    Entrée : formula, un arbre construit avec Var, Not, And, Or, Implies, Iff
             (voir logic.py). Chaque variable a un identifiant entier > 0.
    Retour : une liste de clauses ; chaque clause est un ensemble de littéraux ;
             un littéral est un entier signé (+id = variable, -id = négation).
             La CNF doit être logiquement équivalente à `formula`.
    """
    if isinstance(formula, Iff):
        return to_cnf(And(Implies(formula.a, formula.b), Implies(formula.b, formula.a)))
    
    if isinstance(formula, Implies):
        return to_cnf(Or(Not(formula.a), formula.b))

    if isinstance(formula, Not):
        if isinstance(formula.f, Implies):
            return to_cnf(Not(Or(Not(formula.f.a), formula.f.b)))
        if isinstance(formula.f, Iff):
            return to_cnf(Not(And(
                Implies(formula.f.a, formula.f.b),
                Implies(formula.f.b, formula.f.a),
            )))
        if isinstance(formula.f, And):
            inside_clauses = []
            for sub in formula.f.subs:
                inside_clauses.append(Not(sub))
            return to_cnf(Or(*inside_clauses))
        if isinstance(formula.f, Or):
            inside_clauses = []
            for sub in formula.f.subs:
                inside_clauses.append(Not(sub))
            return to_cnf(And(*inside_clauses))
        if isinstance(formula.f, Not):
            return to_cnf(formula.f.f)

    if isinstance(formula, And):
        inside_clauses = []
        for sub in formula.subs:
            for inside_clause in to_cnf(sub):
                inside_clauses.append(inside_clause)
        return inside_clauses

    if isinstance(formula, Or):
        inside_clauses = []
        for sub in formula.subs:
            inside_clauses.append(to_cnf(sub))
        left_clauses = to_cnf(formula.subs[0])
        right_clauses = to_cnf(formula.subs[1])
        output_clauses = []
        for left in left_clauses:
            for right in right_clauses:
                output_clauses.append(left | right)
        return output_clauses

    if isinstance(formula, Var):
        return [{formula.id}]
    if isinstance(formula, Not) and isinstance(formula.f, Var):
        return [{-formula.f.id}]
    return [formula]
