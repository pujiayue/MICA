"""
WebSearchTool — 给 Act Agent 提供网络搜索能力，供 SimpleDeepSearcher 等任务使用。

搜索后端优先级：
1. SerpAPI（需要 SERPAPI_KEY 环境变量）
2. DuckDuckGo Lite HTML scraping（无需 API key，可能被限流）
3. Fallback: 返回"无法搜索"提示

注册后在 Act Agent 中通过 Tool(name="web_search") 使用。
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any

from openhands.sdk import Action, ImageContent, Observation, TextContent, ToolDefinition
from openhands.sdk.tool import ToolExecutor, register_tool
from pydantic import Field

from mirca.utils.logging import get_logger

logger = get_logger("mirca.act_agent.web_search_tool")

_LAST_SEARCH_TIME: float = 0.0
_MIN_INTERVAL_S: float = 1.5   # rate-limit: max 1 search/1.5s


# ── Action / Observation ─────────────────────────────────────────────────────

class WebSearchAction(Action):
    query: str = Field(description="Search query string")
    num_results: int = Field(default=5, description="Number of results to return (1-10)")


class WebSearchObservation(Observation):
    results: list[dict[str, str]] = Field(default_factory=list)
    query: str = ""
    error: str = ""

    @property
    def to_llm_content(self) -> Sequence[TextContent | ImageContent]:
        if self.error:
            return [TextContent(text=f"Search failed: {self.error}")]
        if not self.results:
            return [TextContent(text=f"No results found for: {self.query}")]
        lines = [f"Search results for: {self.query}\n"]
        for i, r in enumerate(self.results, 1):
            lines.append(f"[{i}] {r.get('title', 'No title')}")
            lines.append(f"    URL: {r.get('url', '')}")
            snippet = r.get("snippet", "")
            if snippet:
                lines.append(f"    {snippet[:200]}")
            lines.append("")
        return [TextContent(text="\n".join(lines))]


# ── Search backends ──────────────────────────────────────────────────────────

def _serpapi_search(query: str, num: int) -> list[dict[str, str]]:
    import os
    key = os.environ.get("SERPAPI_KEY", "")
    if not key:
        raise ValueError("SERPAPI_KEY not set")
    params = urllib.parse.urlencode({
        "q": query,
        "api_key": key,
        "engine": "google",
        "num": num,
    })
    url = f"https://serpapi.com/search.json?{params}"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read())
    results = []
    for item in data.get("organic_results", [])[:num]:
        results.append({
            "title": item.get("title", ""),
            "url": item.get("link", ""),
            "snippet": item.get("snippet", ""),
        })
    return results


def _ddg_search(query: str, num: int) -> list[dict[str, str]]:
    global _LAST_SEARCH_TIME
    # Rate limit
    elapsed = time.time() - _LAST_SEARCH_TIME
    if elapsed < _MIN_INTERVAL_S:
        time.sleep(_MIN_INTERVAL_S - elapsed)
    _LAST_SEARCH_TIME = time.time()

    encoded = urllib.parse.quote_plus(query)
    url = f"https://html.duckduckgo.com/html/?q={encoded}"
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    results: list[dict[str, str]] = []
    # Extract result blocks: <div class="result">
    blocks = re.findall(
        r'class="result__title".*?<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>'
        r'.*?class="result__snippet"[^>]*>(.*?)</a>',
        html,
        re.DOTALL,
    )
    for url_raw, title_raw, snippet_raw in blocks[:num]:
        title = re.sub(r"<[^>]+>", "", title_raw).strip()
        snippet = re.sub(r"<[^>]+>", "", snippet_raw).strip()
        # DDG redirect URL → extract actual URL
        actual_url = url_raw
        if "uddg=" in url_raw:
            m = re.search(r"uddg=([^&]+)", url_raw)
            if m:
                actual_url = urllib.parse.unquote(m.group(1))
        results.append({"title": title, "url": actual_url, "snippet": snippet})

    # Fallback: try simpler pattern if no results
    if not results:
        title_matches = re.findall(
            r'<h2[^>]*class="[^"]*result__title[^"]*"[^>]*>.*?<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>',
            html, re.DOTALL
        )
        for url_raw, title_raw in title_matches[:num]:
            title = re.sub(r"<[^>]+>", "", title_raw).strip()
            results.append({"title": title, "url": url_raw, "snippet": ""})

    return results


# ── Executor ─────────────────────────────────────────────────────────────────

class WebSearchExecutor(ToolExecutor[WebSearchAction, WebSearchObservation]):
    def __call__(self, action: WebSearchAction, conversation: Any = None) -> WebSearchObservation:
        num = max(1, min(10, action.num_results))
        query = action.query.strip()

        if not query:
            return WebSearchObservation(query=query, error="Empty query")

        # Try SerpAPI first, then DDG
        backends = [_serpapi_search, _ddg_search]
        last_err = ""
        for backend in backends:
            try:
                results = backend(query, num)
                if results:
                    return WebSearchObservation(query=query, results=results)
            except ValueError:
                continue   # SerpAPI key missing — skip silently
            except Exception as e:
                last_err = str(e)
                logger.debug("Search backend %s failed: %s", backend.__name__, e)
                continue

        return WebSearchObservation(
            query=query,
            error=f"All search backends failed. Last error: {last_err}",
        )


# ── ToolDefinition ────────────────────────────────────────────────────────────

_WEB_SEARCH_DESCRIPTION = """Search the web for information.

Use this tool to look up facts, current events, documentation, or any information
that requires web access. Returns titles, URLs, and snippets from search results.

Parameters:
- query: The search query (be specific for better results)
- num_results: Number of results to return (default 5, max 10)

Tips:
- Use specific queries for better results (e.g., "Python 3.11 walrus operator example")
- For multi-hop questions, search each fact separately
- Follow up with terminal tool to fetch full page content if needed
"""

_executor = WebSearchExecutor()


class WebSearchTool(ToolDefinition[WebSearchAction, WebSearchObservation]):
    """Web search tool using DuckDuckGo or SerpAPI."""

    @classmethod
    def create(cls, conv_state: Any = None, **kwargs: Any) -> Sequence["WebSearchTool"]:
        return [
            cls(
                description=_WEB_SEARCH_DESCRIPTION,
                action_type=WebSearchAction,
                observation_type=WebSearchObservation,
                executor=_executor,
            )
        ]


# Register the tool so it can be referenced by name
register_tool("web_search", WebSearchTool)
