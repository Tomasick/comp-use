"""UTF-8-safe GBNF grammar for Basalt RIL outputs."""

from __future__ import annotations

PLAIN_CHAR_CLASS = r'[^"\\«»\x00-\x1f]'
ESCAPE_RULE = r'"\\" (["\\/ntr] | "u" [0-9a-fA-F]{4})'

_SHARED_RULES = (
    r"""
click ::= ("click!" | "right!") (xy held?)?
place ::= ("middle!" | "double!" | "triple!" | "move!") xy held?
area ::= "drag!" xy "," xy held?
scroll ::= "scroll!" "-"? [0-9]{1,2} ("," xy)? held?
press ::= ("key!" | "keydown!") keys
keyup ::= "keyup!" keys?
button ::= ("mousedown!" | "mouseup!") (xy held?)?
typed ::= "type!" "\"" (PLAIN | ESCAPE) rest
note ::= ";note!" string
end ::= ("done!" | "fail!") string?
xy ::= [0-9]{1,4} "," [0-9]{1,4}
held ::= ",(" keys ","? ")"
keys ::= key ("," key)*
key ::= [a-zA-Z_] [a-zA-Z0-9_]* | string
string ::= "\"" rest
rest ::= PLAIN* (ESCAPE PLAIN*)* "\""
""".strip()
    .replace("PLAIN", PLAIN_CHAR_CLASS)
    .replace("ESCAPE", ESCAPE_RULE)
)

RIL_GBNF = (
    'root ::= "«" (action note? | end | "answer!" string) "»"\n'
    'action ::= click | place | area | scroll | press | keyup | button | typed | "noop!"\n'
    + _SHARED_RULES
)


def _build_chain_grammar(max_chain_steps: int) -> str:
    follow_tails = "".join(' (">" follow-action)?' for _ in range(max_chain_steps - 1))
    header = (
        'root ::= "«" (chain note? | "noop!" note? | end | "answer!" string) "»"\n'
        f"chain ::= lead-action{follow_tails}\n"
        "lead-action ::= click | place | area | scroll | press | keyup | button | typed\n"
        "follow-action ::= scroll-rel | press | keyup | typed\n"
        'scroll-rel ::= "scroll!" "-"? [0-9]{1,2} held?\n'
    )
    return header + _SHARED_RULES


def build_grammar(*, enabled: bool = True, max_chain_steps: int = 1) -> str | None:
    """Return the Basalt GBNF grammar when enabled, or `None` for unconstrained runs."""
    if not enabled:
        return None
    if max_chain_steps <= 1:
        return RIL_GBNF
    return _build_chain_grammar(max_chain_steps)
