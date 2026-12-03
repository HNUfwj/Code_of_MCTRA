from __future__ import annotations
from typing import Any, Dict, List, Optional
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

class LocalOpenAICompatibleClient:

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float=0, max_tokens: int=2048, timeout: int=180, retries: int=2) -> None:
        if OpenAI is None:
            raise ImportError('openai package is required. Please run: pip install openai')
        self.client = OpenAI(base_url=base_url.rstrip('/'), api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.last_usage = None

    def chat(self, prompt: str, system: Optional[str]=None, max_tokens: Optional[int]=None, temperature: Optional[float]=None) -> str:
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': prompt})
        last_error = None
        for _ in range(max(1, self.retries + 1)):
            try:
                resp = self.client.chat.completions.create(model=self.model, messages=messages, temperature=temperature if temperature is not None else self.temperature, max_tokens=max_tokens or self.max_tokens)
                if getattr(resp.choices[0], 'finish_reason', None) == 'length':
                    raise RuntimeError('Model output was truncated')
                result = resp.choices[0].message.content or ''
                u = getattr(resp, 'usage', None)
                self.last_usage = {'prompt_tokens': getattr(u, 'prompt_tokens', None), 'completion_tokens': getattr(u, 'completion_tokens', None), 'total_tokens': getattr(u, 'total_tokens', None)} if u is not None else None
                return result
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f'LLM request failed: {last_error}')

def build_llm_client(config: Dict[str, Any]) -> Optional[LocalOpenAICompatibleClient]:
    if not config.get('base_url'):
        return None
    return LocalOpenAICompatibleClient(base_url=config.get('base_url', 'http://127.0.0.1:8000/v1'), api_key=config.get('api_key', 'EMPTY'), model=config.get('model', 'Qwen3-VL-32B'), temperature=float(config.get('temperature', 0)), max_tokens=int(config.get('max_tokens', 2048)), timeout=int(config.get('timeout', 180)), retries=int(config.get('retries', 2)))
