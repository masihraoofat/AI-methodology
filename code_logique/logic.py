"""Représentation des formules propositionnelles (fournie — ne pas modifier).

Une formule est un arbre construit avec les classes suivantes. Chaque variable
est identifiée par un entier strictement positif (son *identifiant*).

    Var(3)                      la variable 3
    Not(f)                      négation
    And(f1, f2, ...)            conjonction (n-aire)
    Or(f1, f2, ...)             disjonction (n-aire)
    Implies(a, b)               implication  a -> b
    Iff(a, b)                   équivalence  a <-> b

Chaque formule sait s'évaluer sous une affectation ``a`` (dict {id: bool}) et
donner l'ensemble des variables qu'elle contient.
"""


class Formula:
    def variables(self):
        raise NotImplementedError

    def eval(self, assignment):
        raise NotImplementedError


class Var(Formula):
    def __init__(self, ident):
        self.id = int(ident)

    def variables(self):
        return {self.id}

    def eval(self, a):
        return bool(a[self.id])

    def __repr__(self):
        return "Var(%d)" % self.id


class Not(Formula):
    def __init__(self, f):
        self.f = f

    def variables(self):
        return self.f.variables()

    def eval(self, a):
        return not self.f.eval(a)

    def __repr__(self):
        return "Not(%r)" % (self.f,)


class And(Formula):
    def __init__(self, *subs):
        self.subs = list(subs)

    def variables(self):
        s = set()
        for x in self.subs:
            s |= x.variables()
        return s

    def eval(self, a):
        return all(x.eval(a) for x in self.subs)

    def __repr__(self):
        return "And(%s)" % ", ".join(map(repr, self.subs))


class Or(Formula):
    def __init__(self, *subs):
        self.subs = list(subs)

    def variables(self):
        s = set()
        for x in self.subs:
            s |= x.variables()
        return s

    def eval(self, a):
        return any(x.eval(a) for x in self.subs)

    def __repr__(self):
        return "Or(%s)" % ", ".join(map(repr, self.subs))


class Implies(Formula):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def variables(self):
        return self.a.variables() | self.b.variables()

    def eval(self, x):
        return (not self.a.eval(x)) or self.b.eval(x)

    def __repr__(self):
        return "Implies(%r, %r)" % (self.a, self.b)


class Iff(Formula):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def variables(self):
        return self.a.variables() | self.b.variables()

    def eval(self, x):
        return self.a.eval(x) == self.b.eval(x)

    def __repr__(self):
        return "Iff(%r, %r)" % (self.a, self.b)
