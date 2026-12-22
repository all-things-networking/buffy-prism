"""Certificates in whole numbers and the checker that Lean has verified. Needs Lean 4."""

import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certsyn.exact import Chain, _fraction, certificate, check, checker, every_program, program  # noqa: E402
from certsyn.sketch import fill, table_certificates  # noqa: E402
from certsyn.synth import Spec  # noqa: E402

TOOL = checker(Path(tempfile.mkdtemp(prefix="certsyn-")))
SPEC = Spec.load(ROOT / "experiments" / "certsyn" / "xbar_sketch.toml")
SMALL = SPEC.program.read_text().replace("const B = 4;", "const B = 1;")


def edited(text: str, line: int, word: int, step: int) -> str:
    lines = text.split("\n")
    words = lines[line].split()
    words[word] = str(int(words[word]) + step)
    lines[line] = " ".join(words)
    return "\n".join(lines)


def test_two_states_by_hand():
    """From state 0 with probability 1/3 to state 1, which costs 1 and leads back. The program
    is in state 1 a quarter of the time."""
    third = Fraction(1, 3)
    c = Chain([[(Fraction(0), [(0, 2 * third), (1, third)])], [(Fraction(1), [(0, Fraction(1))])]],
              np.zeros(2, dtype=int), 1)
    for upper in (True, False):
        text, bound = certificate(c, Fraction(1), upper, tol=1e-12)
        assert abs(bound - Fraction(1, 4)) < Fraction(1, 10**8)
        assert "0.2500" in check(TOOL, text) or "0.2499" in check(TOOL, text)


def test_tampered_files_are_rejected():
    c = program(fill(SMALL, {"SWITCH": "mineq < 1", "REMEMBER": ""}))
    d = every_program(fill(SMALL, SPEC.bound["fill"]), SPEC.bound["hole"])
    for chain, upper, last, step in ((c, True, -3, -1), (d, False, -2, 1)):
        text, bound = certificate(chain, Fraction("0.8"), upper)
        assert "REJECTED" not in check(TOOL, text) and "at " in check(TOOL, text)
        assert "REJECTED" in check(TOOL, edited(text, last, 0, step))            # the bound
        assert "not a switch" in check(TOOL, edited(text, 1, 4, 1))               # a probability
        assert "not a switch" in check(TOOL, edited(text, 1, 3, 10**6))           # a next state
        assert check(TOOL, text[: len(text) // 2]) == ""                          # half a file
    # A state without a move: no program exists, and any bound would hold for all of none.
    assert "not a switch" in check(TOOL, "1 1 1\n0\n0\n1\n0\n1000000\n")


def test_unsupported_input_is_refused():
    def refused(f, *a) -> bool:
        try:
            f(*a)
        except ValueError as e:
            return bool(print("  refused:", e)) or True
        return False
    assert refused(_fraction, "1e-16") and refused(_fraction, "0.3333333")
    assert _fraction("0.30000000000000004") == Fraction(3, 10)
    text, hole = fill(SMALL, SPEC.bound["fill"]), SPEC.bound["hole"]
    assert refused(every_program, text.replace(f"bernoulli({hole})", f"bernoulli({hole} * {hole})"),
                   hole)


def test_agrees_with_the_verifier_of_certify():
    from certsyn.model import build
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "p.buffy"
        p.write_text(fill(SMALL, {"SWITCH": "mine + 1 < other", "REMEMBER": ""}))
        k = build(p)
    g = table_certificates(k, SPEC)["loss"]["g"]
    c = program(fill(SMALL, {"SWITCH": "mine + 1 < other", "REMEMBER": ""}))
    bound = certificate(c, Fraction("0.8"), True)[1]
    print(f"  {len(c.rows)} states here, {k.n} there: {float(bound):.9f} and {g:.9f}")
    assert abs(float(bound) - g) < 1e-7


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
