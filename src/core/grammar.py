"""UTF-8-safe GBNF grammar for Basalt RIL outputs."""

from __future__ import annotations

PLAIN_CHAR_CLASS = r'[^"\\«»\x00-\x1f]'
ESCAPE_RULE = r'"\\" (["\\/ntr] | "u" [0-9a-fA-F]{4})'

RIL_GBNF = (
    r"""
root ::= "«" (action note? | end | "answer!" string) "»"
action ::= click | place | area | scroll | press | keyup | button | typed | "noop!"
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


def build_grammar(*, enabled: bool = True) -> str | None:
    """Return the Basalt GBNF grammar when enabled, or `None` for unconstrained runs."""
    return RIL_GBNF if enabled else None
