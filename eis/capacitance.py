from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

# Section 5a
_ELEMENT = re.compile(r"^([A-Za-z]+)(\d+)$")


# Section 5b
@dataclass
class Branch:
    kind: str
    name: str = ""
    children: Sequence["Branch"] = ()

    def elements(self) -> list[str]:
        if self.kind == "element":
            return [self.name]
        return [n for child in self.children for n in child.elements()]


# Section 5c
def parse_circuit(circuit: str) -> Branch:
    text = circuit.replace(" ", "")
    node, position = _parse_series(text, 0)
    if position != len(text):
        raise ValueError(f"Could not parse circuit at position {position}: {circuit!r}")
    return node


# Section 5d
def _parse_series(text: str, i: int) -> tuple[Branch, int]:
    parts, (node, i) = [], _parse_term(text, i)
    parts.append(node)
    while i < len(text) and text[i] == "-":
        node, i = _parse_term(text, i + 1)
        parts.append(node)
    if len(parts) == 1:
        return parts[0], i
    return Branch("series", children=parts), i


# Section 5e
def _parse_term(text: str, i: int) -> tuple[Branch, int]:
    if text.startswith("p(", i):
        i += 2
        branches = []
        while True:
            node, i = _parse_series(text, i)
            branches.append(node)
            if i < len(text) and text[i] == ",":
                i += 1
                continue
            break
        if i >= len(text) or text[i] != ")":
            raise ValueError(f"Unclosed p( in circuit at position {i}")
        return Branch("parallel", children=branches), i + 1

    start = i
    while i < len(text) and text[i] not in "-,)":
        i += 1
    name = text[start:i]
    if not name:
        raise ValueError(f"Empty element in circuit at position {start}")
    return Branch("element", name=name), i


# Section 5f
def cpe_resistor_pairs(circuit: str) -> dict[str, str | None]:
    tree = parse_circuit(circuit)
    pairs: dict[str, str | None] = {
        name: None for name in tree.elements() if _kind_of(name) == "CPE"
    }
    for cpe in pairs:
        pairs[cpe] = _resistor_across(tree, cpe)
    return pairs


# Section 5g
def _kind_of(name: str) -> str:
    match = _ELEMENT.match(name)
    return match.group(1) if match else name


# Section 5h
def _resistor_across(node: Branch, target: str) -> str | None:
    if node.kind == "parallel":
        holder = next((c for c in node.children if target in c.elements()), None)
        if holder is not None:
            deeper = _resistor_across(holder, target)
            if deeper is not None:
                return deeper
            for sibling in node.children:
                if sibling is holder:
                    continue
                for name in sibling.elements():
                    if _kind_of(name) == "R":
                        return name
            return None
    for child in node.children:
        found = _resistor_across(child, target)
        if found is not None:
            return found
    return None


# Section 5i
def pseudo_capacitance(q: float, alpha: float, resistance: float) -> float | None:
    if not alpha or q is None or resistance is None:
        return None
    if q <= 0 or resistance <= 0 or alpha <= 0:
        return None
    exponent = 1.0 / alpha
    return float(q**exponent * resistance ** (exponent - 1.0))


# Section 5j
def capacitance_rows(result) -> list[dict]:
    if not result.success:
        return []

    values = dict(zip(result.param_names, [float(v) for v in result.values]))
    rows: list[dict] = []

    for cpe, resistor in cpe_resistor_pairs(result.circuit).items():
        q = values.get(f"{cpe}_0")
        alpha = values.get(f"{cpe}_1")
        resistance = values.get(resistor) if resistor else None
        rows.append(
            {
                "Sweep": result.sweep_id,
                "Element": cpe,
                "Paired R": resistor or "",
                "Q (Ohm^-1 s^alpha)": q,
                "alpha": alpha,
                "R (Ohm)": resistance,
                "C (F)": (
                    pseudo_capacitance(q, alpha, resistance)
                    if resistor is not None
                    else None
                ),
                "Note": "" if resistor else "no resistor in parallel, C undefined",
            }
        )

    for name in parse_circuit(result.circuit).elements():
        if _kind_of(name) != "Zarc":
            continue
        resistance, tau = values.get(f"{name}_0"), values.get(f"{name}_1")
        gamma = values.get(f"{name}_2")
        rows.append(
            {
                "Sweep": result.sweep_id,
                "Element": name,
                "Paired R": f"{name}_0",
                "Q (Ohm^-1 s^alpha)": None,
                "alpha": gamma,
                "R (Ohm)": resistance,
                "C (F)": (
                    float(tau / resistance)
                    if resistance and tau is not None and resistance > 0
                    else None
                ),
                "Note": "from tau / R",
            }
        )

    return rows


# Section 5k
def all_capacitance_rows(results: Sequence) -> list[dict]:
    return [row for result in results for row in capacitance_rows(result)]
