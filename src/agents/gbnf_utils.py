from __future__ import annotations

import re
from typing import Any


def _sanitize_rule_name(name: str) -> str:
    """Map a schema definition name to a valid GBNF rule identifier."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return cleaned or "value"


class _GbnfBuilder:
    """Convert a JSON Schema dict (Pydantic style) into GBNF rules."""

    def __init__(self, definitions: dict[str, Any]) -> None:
        self.definitions = definitions
        self.rules: dict[str, str] = {}

    def ref_rule(self, ref: str) -> str:
        """Return the rule name for a local ``$ref``, emitting it once."""
        name = _sanitize_rule_name(ref.split("/")[-1])
        if name == "root":
            name = "ref-root"
        if name not in self.rules:
            self.rules[name] = r'([^"\\] | "\\" .)*'
            target: Any = self.definitions
            parts = ref.removeprefix("#/").split("/")
            if parts and parts[0] == "$defs":
                parts = parts[1:]
            for part in parts:
                if isinstance(target, dict):
                    target = target.get(part, {})
            self.rules[name] = self._expression(
                target if isinstance(target, dict) else {}
            )
        return name

    def _string_rule(self) -> str:
        return r'"\"" ([^"\\] | "\\" .)* "\""'

    def _expression(self, node: Any) -> str:
        if not isinstance(node, dict):
            return r"([...] | .)*"
        if "$ref" in node:
            return self.ref_rule(str(node["$ref"]))
        if "enum" in node:
            options = " | ".join(json_literal(v) for v in node["enum"])
            return f"({options})"
        if "anyOf" in node:
            options = " | ".join(self._expression(v) for v in node["anyOf"])
            return f"({options})"
        node_type = node.get("type")
        if node_type == "string":
            return self._string_rule()
        if node_type == "integer":
            return r'("-")? ([0-9] | [1-9] [0-9]*)'
        if node_type == "number":
            return r'("-")? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?'
        if node_type == "boolean":
            return r'("true" | "false")'
        if node_type == "null":
            return r'"null"'
        if node_type == "array":
            items = self._expression(node.get("items", {}))
            return f'"[" ws ({items} (ws "," ws {items})*)? ws "]"'
        if node_type == "object" or "properties" in node:
            return self._object_rule(node)
        return r'([^"\\] | "\\" .)*'

    def _object_rule(self, node: dict[str, Any]) -> str:
        properties: dict[str, Any] = node.get("properties", {})
        required = set(node.get("required", []))
        required_parts = [
            f'"{json_escape(key)}" ws ":" ws {self._expression(sub)}'
            for key, sub in properties.items()
            if key in required
        ]
        optional_parts = [
            f'"{json_escape(key)}" ws ":" ws {self._expression(sub)}'
            for key, sub in properties.items()
            if key not in required
        ]
        inner = ""
        if required_parts:
            inner = ' ws "," ws '.join(required_parts)
        nested = ""
        for part in reversed(optional_parts):
            nested = part if not nested else f'{part} (ws "," ws {nested})?'
        if nested:
            nested = f"({nested})?"
            inner = f'{inner} (ws "," ws {nested})?' if inner else nested
        if not inner:
            return r'"{" ws "}"'
        return '"{" ws ' + inner + ' ws "}"'


def json_escape(text: str) -> str:
    """Escape a literal for embedding inside a GBNF double-quoted terminal."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def json_literal(value: Any) -> str:
    """Render a JSON scalar as a GBNF terminal."""
    if value is None:
        return '"null"'
    if value is True:
        return '"true"'
    if value is False:
        return '"false"'
    if isinstance(value, (int, float)):
        return f'"{value}"'
    return f'"{json_escape(str(value))}"'


def json_schema_to_gbnf(schema: dict[str, Any]) -> str:
    """Convert a JSON Schema mapping to a GBNF grammar string.

    Only structural keywords are honored (``type``, ``properties``,
    ``required``, ``items``, ``enum``, ``anyOf``, ``$ref``/``$defs``).
    Numeric bounds and string formats are intentionally unenforced:
    the grammar guarantees syntax while Pydantic keeps validating
    semantics after parsing.
    """
    builder = _GbnfBuilder(schema.get("$defs", {}))
    root_expression = builder._expression(schema)
    lines = ["root ::= " + root_expression, "ws ::= ([ \\t\\n\\r])*"]
    for name, expression in builder.rules.items():
        lines.append(f"{name} ::= {expression}")
    return "\n".join(lines) + "\n"


def pydantic_to_gbnf(model_class: Any) -> str:
    """Generate a GBNF grammar from a Pydantic model class."""
    if hasattr(model_class, "model_json_schema"):
        schema = model_class.model_json_schema()
    else:
        schema = model_class.schema()
    return json_schema_to_gbnf(schema)
