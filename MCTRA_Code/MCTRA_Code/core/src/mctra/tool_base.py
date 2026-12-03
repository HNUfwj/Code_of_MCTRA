from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict

@dataclass
class Observation:
    success: bool
    data: Dict[str, Any] = field(default_factory=dict)
    summary: str = ''

@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    execute: Callable[[Dict[str, Any]], Observation]

class ToolRegistry:

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def describe_for_llm(self) -> str:
        if not self._tools:
            return 'No tools available.'
        lines = ['Available tools:']
        for i, tool in enumerate(self._tools.values(), 1):
            params_desc = _format_json_schema(tool.parameters)
            lines.append(f'\n{i}. **{tool.name}** — {tool.description}')
            if params_desc:
                lines.append(f'   Parameters: {params_desc}')
        return '\n'.join(lines)

def _format_json_schema(schema: dict, indent: int=0) -> str:
    props = schema.get('properties', {})
    required = schema.get('required', [])
    if not props:
        return ''
    parts = []
    for name, p in props.items():
        req_mark = ' (required)' if name in required else ''
        ptype = p.get('type', 'string')
        desc = p.get('description', '')
        parts.append(f'{name}: {ptype}{req_mark} — {desc}')
    return ', '.join(parts)
