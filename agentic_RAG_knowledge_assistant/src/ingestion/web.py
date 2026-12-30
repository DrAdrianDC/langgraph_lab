"""Tutorial ingestion adapter: public web pages."""

from __future__ import annotations

import re

import bs4
import requests
from langchain_core.documents import Document

from src.config import SOURCE_URLS

_NOISE_TAGS = ("script", "style", "nav", "footer", "noscript", "svg", "form")


def _clean_text(text: str) -> str:
    """Collapse noisy whitespace produced by HTML extraction."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def load_web_page(url: str, bs_kwargs: dict | None = None) -> list[Document]:
    """Fetch a URL and return a Document with the main page text."""
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    soup = bs4.BeautifulSoup(response.text, "html.parser", **(bs_kwargs or {}))
    for tag_name in _NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    root = soup.find("article") or soup.find("main") or soup.body or soup
    page_text = _clean_text(root.get_text(separator="\n"))
    return [
        Document(
            page_content=page_text,
            metadata={"source": url, "url": url, "doc_id": url, "title": title},
        )
    ]


class WebPagesSource:
    """Load the configured list of web pages used by the LangGraph tutorial."""

    name = "web"

    def __init__(self, urls: list[str] | None = None) -> None:
        self.urls = urls if urls is not None else SOURCE_URLS

    def load(self) -> list[Document]:
        documents: list[Document] = []
        for url in self.urls:
            documents.extend(load_web_page(url))
        return documents
