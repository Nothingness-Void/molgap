"""Reversible lexical SMILES tokenization with a frozen, closed vocabulary."""
import re


PAD = 0
TOKEN = re.compile(r"\[[^\[\]]+\]|Br|Cl|%[0-9]{2}|[BCNOPSFIbcnops*0-9().=#+:/\\@\-$]")


def lex(smiles):
    tokens = TOKEN.findall(smiles)
    if not tokens or "".join(tokens) != smiles:
        raise ValueError(f"Unsupported SMILES syntax: {smiles!r}")
    return tokens
