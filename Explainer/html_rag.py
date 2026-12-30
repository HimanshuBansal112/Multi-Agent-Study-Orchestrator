import os
import re
import time
from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from markdownify import markdownify
import tiktoken
from llama_index.core import (
    Document,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.schema import TextNode
from qdrant_client import QdrantClient


path = str((Path(__file__).parent / "..").resolve())
path = os.path.join(path, "DataBase")
load_dotenv(os.path.join(path, ".env"))

embedding_name = "Notes_Embedding"
client = QdrantClient(path=os.path.join(path, "qdrant_storage"))


def configure_embeddings():
    Settings.llm = None
    Settings.embed_model = OpenAIEmbedding(
        model_name="openai/text-embedding-3-small",
        api_key=os.environ["OPENROUTER_API_KEY"],
        api_base="https://openrouter.ai/api/v1",
    )


def get_vector_store():
    return QdrantVectorStore(client=client, collection_name=embedding_name)


configure_embeddings()


def chunk_markdown(
    doc: Document, min_tokens=100, max_tokens=512, chunk_overlap=100
) -> list[TextNode]:
    enc = tiktoken.get_encoding("cl100k_base")
    encode = lambda s: enc.encode(s, disallowed_special=())
    token_len = lambda s: len(encode(s))

    md_parser = MarkdownNodeParser()
    splitter = SentenceSplitter(
        chunk_size=max_tokens, chunk_overlap=chunk_overlap, tokenizer=encode
    )

    raw_nodes = md_parser.get_nodes_from_documents([doc])
    if not raw_nodes:
        return []

    sized_nodes: list[TextNode] = []
    for node in raw_nodes:
        text = node.text.strip()
        if not text:
            continue
        if token_len(text) > max_tokens:
            for part in splitter.split_text(text):
                part = part.strip()
                if part:
                    sized_nodes.append(
                        TextNode(text=part, metadata=dict(node.metadata))
                    )
        else:
            sized_nodes.append(TextNode(text=text, metadata=dict(node.metadata)))

    merged: list[TextNode] = []
    buffer_text = ""
    buffer_meta: dict = {}
    buffer_headers: list[str] = []

    def flush() -> None:
        nonlocal buffer_text, buffer_meta, buffer_headers
        if buffer_text:
            meta = dict(buffer_meta)
            if buffer_headers:
                meta["header_path"] = " | ".join(buffer_headers)
            merged.append(TextNode(text=buffer_text, metadata=meta))
        buffer_text = ""
        buffer_meta = {}
        buffer_headers = []

    for node in sized_nodes:
        header = node.metadata.get("header_path", "")
        if not buffer_text:
            buffer_text = node.text
            buffer_meta = dict(node.metadata)
            buffer_headers = [header] if header else []
            continue

        combined = f"{buffer_text}\n\n{node.text}"
        needs_merge = (
            token_len(buffer_text) < min_tokens or token_len(node.text) < min_tokens
        )
        if needs_merge and token_len(combined) <= max_tokens:
            buffer_text = combined
            if header and header not in buffer_headers:
                buffer_headers.append(header)
        else:
            flush()
            buffer_text = node.text
            buffer_meta = dict(node.metadata)
            buffer_headers = [header] if header else []

    flush()
    return merged


def create_embeddings(
    text,
    source="notes",
    overwrite=True,
    min_tokens=100,
    max_tokens=512,
    chunk_overlap=100,
):
    if overwrite and client.collection_exists(embedding_name):
        client.delete_collection(embedding_name)

    doc = Document(text=text, metadata={"source": source})
    nodes = chunk_markdown(
        doc, min_tokens=min_tokens, max_tokens=max_tokens, chunk_overlap=chunk_overlap
    )
    if not nodes:
        raise ValueError(f"No chunks created for source='{source}'")

    for i, node in enumerate(nodes):
        node.metadata["chunk_idx"] = i
    storage_context = StorageContext.from_defaults(vector_store=get_vector_store())
    return VectorStoreIndex(nodes, storage_context=storage_context)


def get_embeddings():
    return VectorStoreIndex.from_vector_store(vector_store=get_vector_store())


class ScientificHTMLExtractor:
    def __init__(self):
        self.eq_counter = 1

    def extract(self, html: str) -> str:
        soup = BeautifulSoup(html, "lxml")
        for script in soup.find_all("script", type=re.compile(r"math/tex")):
            latex = script.get_text(strip=True)

            replacement = f"\n<EQUATION_{self.eq_counter}>\n$$\n{latex}\n$$\n"

            script.replace_with(soup.new_string(replacement))

            self.eq_counter += 1

        for ann in soup.find_all("annotation", {"encoding": "application/x-tex"}):
            latex = ann.get_text(strip=True)

            replacement = f"\n<EQUATION_{self.eq_counter}>\n$$\n{latex}\n$$\n"

            if ann.parent:
                ann.parent.replace_with(soup.new_string(replacement))

            self.eq_counter += 1

        for math in soup.find_all("math"):
            replacement = f"\n<MATHML_{self.eq_counter}>\n{str(math)}\n"

            math.replace_with(soup.new_string(replacement))

            self.eq_counter += 1

        for sup in soup.find_all("sup"):
            sup.replace_with(f"^({sup.get_text(strip=True)})")

        for sub in soup.find_all("sub"):
            sub.replace_with(f"_({sub.get_text(strip=True)})")

        for tag in soup.find_all(["style", "noscript", "iframe", "canvas"]):
            tag.decompose()

        for script in soup.find_all("script"):
            script.decompose()

        markdown = markdownify(str(soup), heading_style="ATX")

        markdown = re.sub(r"\n{3,}", "\n\n", markdown)

        markdown = re.sub(r"[ \t]+", " ", markdown)

        return markdown.strip()


def compare(index, query, k=5):
    retriever = index.as_retriever(similarity_top_k=k)
    matches = retriever.retrieve(query)

    context = "\n\n".join(
        f"Section: {m.metadata.get('header_path', '').strip('/') or 'General'}\n{m.get_content()}"
        for m in matches
    )

    return f"""Context:
{context}

Question:
{query}
"""
    return prompt
