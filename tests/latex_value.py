"""Read a spectrum back from its LaTeX output and evaluate it.

`evaluate` does not go through LaTeX, so this is what finds wrong signs and coefficients in the output alone.
"""

import re

import numpy as np

from spinspec.numeric import wigner3j

SUM = r"\sum_{\ell_1, \ell_2}"
SUM_1 = re.compile(r"\\sum_\{\\ell_1(?:,\\ \\ell_1\+\\ell'\+\\ell\\ \\text\{(even|odd)\})?\}")


class Reader:
    """LaTeX → a function f(ells), where ells is {"\\ell": ℓ, "\\ell_1": ℓ1, "\\ell_2": ℓ2}.

    values   values of the symbols {r"\rho": 0.3, …}; for ℓ-dependent coefficients, {"b": array}
    scan_cl  function (A, B) → array, for C_{ℓ1}^{A, B} and C_ℓ^{A, B}
    sky_cl   function (A, B) → array, for C_ℓ^{A B}
    mean     function for ⟨A⟩_Ω
    eb_cl    function (u, v, A, B) → array, for C^{uv}[A, B] (formulas of `compact()`)
    is_mask  function: is this the name of a mask? C^{W W} and C^{W E}[B] are also read with eb_cl (None for a missing A or B)

    Formulas of mixing matrices can be read too: put "\\ell'" into ells.
    """

    def __init__(self, values, scan_cl, sky_cl, mean=None, l1_max=0, l2_max=0, eb_cl=None, is_mask=lambda name: False):
        self.values, self.scan_cl, self.sky_cl, self.mean, self.eb_cl = values, scan_cl, sky_cl, mean, eb_cl
        self.l1_max, self.is_mask = l1_max, is_mask
        self.pairs = [(i, j) for i in range(l1_max + 1) for j in range(l2_max + 1)]

    def read(self, latex):
        text = re.sub(r"\\begin\{aligned\}|\\end\{aligned\}|&\\quad|\\\\\n|&=", lambda m: "=" if m[0] == "&=" else " ", latex)
        self.s, self.i = text.split("=", 1)[1], 0
        f = self.sum_()
        assert self.peek() == "", self.s[self.i:][:80]
        return f

    # ---- tokens
    def peek(self):
        while m := re.compile(r"\s+|\\,|\\cdot\b").match(self.s, self.i):  # SymPy 1.12 writes 2 \cdot (2b+1)
            self.i = m.end()
        m = re.compile(r"\\left\\langle|\\left.|\\right.|\\[a-zA-Z]+|\d+|.").match(self.s, self.i)
        return m[0] if m else ""

    def take(self, *expected):
        t = self.peek()
        assert not expected or t in expected, (t, expected, self.s[self.i:][:80])
        self.i += len(t)
        return t

    def raw(self):
        """The string inside {…}."""
        self.take("{")
        start, depth = self.i, 1
        while depth:
            depth += {"{": 1, "}": -1}.get(self.s[self.i], 0)
            self.i += 1
        return self.s[start:self.i - 1]

    # ---- formulas
    def sum_(self):
        items = []
        while True:
            t = self.peek()
            if t in "+-" and t:
                self.take()
            elif items:
                break
            items.append((-1 if t == "-" else 1, self.product()))
        return lambda e: sum(sign * f(e) for sign, f in items)

    def product(self):
        factors = []
        while (t := self.peek()) and t not in ("+", "-", "}", ")", r"\right)", r"\right]", r"\right|", "&", r"\end"):
            if self.s.startswith(SUM, self.i):
                self.i += len(SUM)
                rest = self.product()
                factors.append(lambda e: sum(rest({**e, r"\ell_1": i, r"\ell_2": j}) for i, j in self.pairs))
            elif m := SUM_1.match(self.s, self.i):
                self.i = m.end()
                rest, odd = self.product(), {None: None, "even": 0, "odd": 1}[m[1]]
                factors.append(lambda e: sum(rest({**e, r"\ell_1": i}) for i in range(self.l1_max + 1)
                                             if odd is None or (i + e[r"\ell'"] + e[r"\ell"]) % 2 == odd))
            else:
                factors.append(self.power(self.atom()))
        return lambda e: np.prod([f(e) for f in factors])

    def power(self, f):
        if self.peek() != "^":
            return f
        self.take()
        n = self.braces()
        return lambda e: f(e) ** n(e)

    def cases(self):
        """Formulas split by the parity of ℓ1+ℓ2+ℓ."""
        rows = []
        for name in ("even", "odd"):
            rows.append(self.sum_())
            self.peek()
            end = rf"& \ell_1+\ell_2+\ell\ \text{{{name}}} " + (r"\\" if name == "even" else r"\end{cases}")
            assert self.s.startswith(end, self.i), self.s[self.i:][:80]
            self.i += len(end)
        return lambda e: rows[(e[r"\ell_1"] + e[r"\ell_2"] + e[r"\ell"]) % 2](e)

    def group(self, close):
        f = self.sum_()
        self.take(close)
        return f

    def braces(self):
        self.take("{")
        return self.group("}")

    def atom(self):
        self.peek()
        name = next((k for k in sorted(self.values, key=len, reverse=True) if self.s.startswith(k, self.i)), None)
        if name:  # a coefficient. The superscript of g^{(1)} is part of its name
            self.i += len(name)
            if not isinstance(self.values[name], np.ndarray):
                return lambda e: self.values[name]
            self.take("_")
            ell = self.raw()
            return lambda e: self.values[name][e[ell]]
        t = self.take()
        if t.isdigit():
            return lambda e: float(t)
        if t in ("(", "{", r"\left(", r"\left["):
            return self.group({"(": ")", "{": "}", r"\left(": r"\right)", r"\left[": r"\right]"}[t])
        if t == r"\left|":
            f = self.group(r"\right|")
            return lambda e: abs(f(e))
        if t == r"\frac":
            a, b = self.braces(), self.braces()
            return lambda e: a(e) / b(e)
        if t == r"\sqrt":
            f = self.braces()
            return lambda e: np.sqrt(max(f(e).real, 0))
        if t in (r"\cos", r"\sin"):
            n = 1
            if self.peek() == "^":
                self.take()
                n = int(self.raw())
            f = self.braces()
            return lambda e: getattr(np, t[1:])(f(e)) ** n
        if t == "e":
            self.take("^")
            f = self.braces()
            return lambda e: np.exp(f(e))
        if t in (r"\operatorname", r"\overline"):  # complex coefficients: \operatorname{re}{\left(c\right)}, \overline{c}
            part = self.raw() if t == r"\operatorname" else "conj"
            f = self.braces()
            return lambda e: {"re": np.real, "im": np.imag, "conj": np.conj}[part](f(e))
        if t == r"\mathrm":
            part = self.raw()
            self.take(r"\left[")
            f = self.group(r"\right]")
            return lambda e: f(e).real if part == "Re" else f(e).imag
        if t == r"\begin":
            name = self.raw()
            if name == "cases":
                return self.cases()
            assert name == "pmatrix"
            end = self.s.index(r"\end{pmatrix}", self.i)
            rows = [re.findall(r"\\ell(?:_\d|')?|-?\d+", r) for r in self.s[self.i:end].split(r"\\")]
            self.i = end + len(r"\end{pmatrix}")
            assert [len(r) for r in rows] == [3, 3]
            return lambda e: wigner3j(*(e[x] for x in rows[0]), *map(int, rows[1]))
        if t == r"\left\langle":
            end = self.s.index(r"\right\rangle_{\Omega}", self.i)
            value = self.mean(self.s[self.i:end].strip())
            self.i = end + len(r"\right\rangle_{\Omega}")
            return lambda e: value
        if t == "C":
            self.take("_")
            ell = self.raw()
            self.take("^")
            label = self.raw()
            parts = re.findall(r"\([^)]*\)|\S+", label)
            if self.peek() != r"\left[" and all(map(self.is_mask, parts)):
                cl = self.eb_cl(*parts, None, None)
                return lambda e: cl[e[ell]]
            if self.peek() == r"\left[":
                start = self.s.index("[", self.i) + 1
                self.i = self.s.index(r"\right]", start)
                fields = self.s[start:self.i].strip().split(r",\, ")
                self.take(r"\right]")
                cl = self.eb_cl(*parts, fields[0], fields[-1])
                return lambda e: cl[e[ell]]
            scan = r",\, " in label
            assert scan or ell != r"\ell_1", label
            a, b = label.split(r",\, " if scan else r"\, " if r"\, " in label else " ")
            cl = (self.scan_cl if scan else self.sky_cl)(a, b)
            return lambda e: cl[e[ell]]
        if t == r"\delta":
            self.take("_")
            assert self.raw() == r"\ell 0"
            return lambda e: float(e[r"\ell"] == 0)
        if t == r"\pi":
            return lambda e: np.pi
        if t == "i":
            return lambda e: 1j
        assert t == r"\ell", (t, self.s[self.i:][:80])
        m = re.compile(r"_\d|'").match(self.s, self.i)
        self.i = m.end() if m else self.i
        ell = t + (m[0] if m else "")
        return lambda e: e[ell]
