def is_satisfiable(clauses):
    """
    Décide si une CNF est satisfiable, par résolution.

    Entrée : clauses, une liste de clauses ; une clause est un ensemble de
             littéraux ; un littéral est un entier signé (+id / -id).
    Retour : True si la CNF est satisfiable ; False si la résolution dérive
             la clause vide (donc insatisfiable).
    """
    if set() in clauses:
        return False

    while True:
        N = [] 
        for c_i in clauses:
            for c_j in clauses:
                if c_i != c_j:
                    new_clause = resolutionRule(c_i, c_j)
                    if new_clause is None:
                        continue
                    if len(new_clause) == 0:
                        return False
                    if new_clause not in clauses:
                        N.append(new_clause)
        if not N:
            return True
        clauses.extend(N)

def resolutionRule(c_i, c_j):
    p = None
    for literal in c_i:
        if -literal in c_j:
            p = literal
            break
    if p is None:
        return None
    new_clause = set()
    for literal in c_i:
        if literal != p:
            new_clause.add(literal)
    for literal in c_j:
        if literal != -p:
            new_clause.add(literal)
    return new_clause
