import asyncio
import json
import os
import subprocess
import time
from datetime import datetime
from typing import Annotated, Literal, Sequence
from pathlib import Path
import re
import signal

import instructor
import jiter
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openrouter import ChatOpenRouter
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any

max_history = 5
is_test = False
if os.path.isfile("DataBase/test.lock"):
    is_test = True
    with open("DataBase/test.lock", "a") as f:
        f.write("\n#Applied the rule - By Server")


def list_checkpoints(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    history = list(orchestrator.get_state_history(config))
    history.reverse()
    return history


top = str((Path(__file__).parent).resolve())
path = os.path.join(top, "DataBase")
load_dotenv(os.path.join(path, ".env"))

explainer_agent_prompt = """
Steps:
1. Load_embedding
2. Search_material
3. Answer

Rules:
- Fail fast: If notes are unavailable or embeddings fail, stop immediately. Apologize and state the reason.
- Retry search: If the first search lacks needed details, run up to 3 rephrased searches keeping the question's key technical terms. When comparing or defining related terms, also search for the broader concept or any related table.
- Not found: Say "not found" ONLY if ALL searches return no relevant details. Otherwise, answer from what was retrieved.
- Combine retrieved facts: You MAY connect facts spread across retrieved bullets, tables, and broader definitions (e.g., applying a general definition to a specific item listed under it).
- Grounding: If study material is required, use ONLY retrieved notes—never your own knowledge. Do NOT guess or fill in details missing from all retrieved text.
- Comparisons: When comparing concepts, preserve all distinguishing table/list attributes from the notes.
"""

notes_agent_prompt = """
Start-up (do once before your first Update notes or Insert relative):
1. Find material
2. Read material
3. Read notes (check current state)

After start-up:
- Call Read material, Update notes, Insert relative, or other needed steps in any order.
- Do NOT repeat all 3 start-up steps before each edit; only repeat Find material or Read notes when actually needed.

Rules:
- Include every point from the provided PDFs; omit nothing.
- Do NOT add anything unsupported by the PDFs.
- Group by topic with concise bullets.
- Include definitions, advantages, disadvantages, applications, examples, and comparisons whenever present.
- Self-contained concepts: State each concept's core defining properties directly in its own bullets—even if that detail also appears in a table or summary elsewhere.
- Inherited details: When describing a specific variant or sub-concept under a broader one, restate the broader concept's relevant defining properties in that same bullet.
"""

quiz_agent_prompt = """
Steps:
1. Read the study notes first.
2. Check `remaining` before adding each question (prevents errors).

Content:
- Source: Generate questions and correct answers ONLY from the notes. No outside details.
- Distractors: Must be clearly false, NOT a true fact about another topic.

Title (single line, question only):
- NO numbers/labels (e.g., Q1, Q-1, Question 1).
- NO hints, explanations, or formatting.

Description:
- May be empty or multi-line.
- NO Markdown or other formatting.

Counts & limits:
- Add the exact requested count per category—no more, no less.
- Skip unrequested or 0-count categories.
- Character limits: Subtract 10 from any stated limit (e.g., max 90 for a 100-char limit) to prevent errors.
"""

sub_agent_prompts = {
    "notes": notes_agent_prompt,
    "explainer": explainer_agent_prompt,
    "questions": quiz_agent_prompt,
}


def check_history(history):
    prev = None
    for msg in history:
        if type(msg) is type(prev):
            raise Exception(f"Found {msg} and {prev} to be same instance {type(prev)}")
        prev = msg


def find_directive(state):
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and getattr(msg, "name", None) == "Orchestrator":
            return msg.content
    raise ValueError("No orchestrator directive found.")


def _normalize_tool_image_block(block: dict[str, Any]) -> dict[str, Any] | None:
    btype = block.get("type")
    if btype == "image_url" and "image_url" in block:
        return block
    if btype != "image":
        return None
    if url := block.get("url"):
        return {"type": "image_url", "image_url": {"url": url}}
    data = block.get("base64") or block.get("data")
    if data:
        mime_type = block.get("mime_type") or block.get("mimeType") or "image/png"
        if isinstance(data, str) and data.startswith("data:"):
            return {"type": "image_url", "image_url": {"url": data}}
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{data}"},
        }
    return None


class OpenRouterSubAgentChatModel(ChatOpenRouter):
    """ChatOpenRouter subclass adapting ToolMessage content for OpenAI/Azure."""

    def _create_message_dicts(
        self, messages: list[BaseMessage], stop: list[str] | None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        raw_dicts, params = super()._create_message_dicts(messages, stop)
        normalized: list[dict[str, Any]] = []
        pending_images: list[dict[str, Any]] = []

        def flush_images() -> None:
            if pending_images:
                normalized.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Images returned by the preceding tool call(s):",
                            },
                            *pending_images,
                        ],
                    }
                )
                pending_images.clear()

        for msg_dict in raw_dicts:
            if msg_dict.get("role") == "tool" and isinstance(
                msg_dict.get("content"), list
            ):
                text_parts: list[str] = []
                image_parts: list[dict[str, Any]] = []
                raw_unknown: list[Any] = []
                for block in msg_dict["content"]:
                    if isinstance(block, str):
                        text_parts.append(block)
                    elif isinstance(block, dict):
                        if block.get("type") == "text" and "text" in block:
                            text_parts.append(str(block["text"]))
                        elif (img := _normalize_tool_image_block(block)) is not None:
                            image_parts.append(img)
                        else:
                            raw_unknown.append(block)
                    else:
                        raw_unknown.append(block)

                if image_parts or not raw_unknown:
                    for extra in raw_unknown:
                        text_parts.append(json.dumps(extra, ensure_ascii=False))
                    if image_parts:
                        pending_images.extend(image_parts)
                        text_parts.append(
                            f"Returned {len(image_parts)} image(s), "
                            "attached in the following user message."
                        )
                    msg_dict = {
                        **msg_dict,
                        "content": "\n".join(text_parts),
                    }
                normalized.append(msg_dict)
            else:
                flush_images()
                normalized.append(msg_dict)

        flush_images()
        return normalized, params


class SubAgent:
    registry: dict[str, "SubAgent"] = {}

    def __init__(self, name, MCP_name, MCP_port):
        self.name = name
        self.history = []
        self.MCP_name = MCP_name
        self.MCP_port = MCP_port

    def preprocess_history(
        self, history: list[BaseMessage], query: str, max_context: int
    ) -> list[BaseMessage]:
        cleaned_chat: list[BaseMessage] = []

        for msg in history:
            if isinstance(msg, ToolMessage):
                continue

            if isinstance(msg, AIMessage):
                content = msg.content
                if isinstance(content, list):
                    chat_parts = []
                    for item in content:
                        if isinstance(item, dict):
                            if item.get("type") in ("thinking", "reasoning"):
                                continue
                            chat_parts.append(
                                item.get("text", "") or item.get("content", "")
                            )
                        elif isinstance(item, str):
                            chat_parts.append(item)
                    content = " ".join(part for part in chat_parts if part).strip()

                if not content:
                    continue
                cleaned_chat.append(AIMessage(content=str(content)))

            elif isinstance(msg, HumanMessage):
                cleaned_chat.append(msg)

        cleaned_chat.append(HumanMessage(content="[AI] " + query))

        merged_tool_split: list[BaseMessage] = []
        for msg in cleaned_chat:
            if merged_tool_split and type(merged_tool_split[-1]) is type(msg):
                merged_tool_split[-1] = type(msg)(
                    content=f"{merged_tool_split[-1].content}\n\n{msg.content}"
                )
            else:
                merged_tool_split.append(msg)

        if max_context and len(merged_tool_split) > max_context * 2:
            trimmed_chat = merged_tool_split[-(max_context * 2) :]
        else:
            trimmed_chat = merged_tool_split

        while trimmed_chat and not isinstance(trimmed_chat[0], HumanMessage):
            trimmed_chat.pop(0)

        return trimmed_chat

    async def create(self):
        self.client = MCPAdapter(
            {
                "mcpServers": {
                    self.MCP_name: {
                        "type": "sse",
                        "url": f"http://127.0.0.1:{self.MCP_port}/sse",
                    }
                }
            }
        )
        tools = await self.client.list_tools()
        api_key = os.getenv("OPENROUTER_API_KEY")
        provider_config = {
            "only": ["azure"],
            "allow_fallbacks": False,
            "zdr": True,
            "data_collection": "deny",
        }
        llm_kwargs = {
            "model": "openai/gpt-6-luna",
            "max_completion_tokens": 128000,
            "timeout": None,
            "max_retries": 2,
            "api_key": api_key,
            "streaming": True,
            "openrouter_provider": provider_config,
            "reasoning": {"effort": "high", "summary": "auto"},
        }
        if is_test:
            llm_kwargs["seed"] = 42
        self.llm = OpenRouterSubAgentChatModel(**llm_kwargs)

        self.agent = create_agent(
            self.llm, tools, system_prompt=sub_agent_prompts[self.name]
        )

        with open(f"agent_{self.name}.log", "a", encoding="utf-8") as file:
            file.write(
                f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Session Started\n"
            )
        SubAgent.registry[self.name] = self

    def extract_response(self, response):
        for msg in reversed(response["messages"]):
            if isinstance(msg, AIMessage):
                content = msg.content
                if content is None:
                    continue
                if isinstance(content, list):
                    candidates = []
                    for item in content:
                        if isinstance(item, dict):
                            if item.get("type") in ("thinking", "reasoning"):
                                continue
                            if "text" in item:
                                candidates.append(item["text"])
                            elif "content" in item:
                                candidates.append(item["content"])
                        elif isinstance(item, str):
                            candidates.append(item)
                    if candidates:
                        return candidates[-1].strip()
                if isinstance(content, str):
                    return content.strip()
        return ""

    async def query(
        self, query, history: list[BaseMessage], callbacks=None, max_context: int = 5
    ):
        query = "[AI] " + query
        working_history = self.preprocess_history(history, query, max_context)
        response = await self.agent.ainvoke(
            {"messages": working_history}, config={"callbacks": callbacks}
        )

        text = self.extract_response(response)
        if not text:
            text = "Error: Agent returned an empty or invalid response."

        updated_history = working_history + [AIMessage(content=text)]
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(f"agent_{self.name}.log", "a", encoding="utf-8") as file:
            file.write(f"[{current_time}] {response}\n")
        return text, updated_history


def make_agent_node(agent_key: str, node_name: str):
    async def node(state: SuperManagerState, config=None):
        directive = find_directive(state)
        agent = SubAgent.registry[agent_key]

        queue = config["configurable"].get("token_queue") if config else None
        callbacks = [StreamingCallbackHandler(queue, node_name)] if queue else []

        history = state.get("sub_histories", {}).get(agent_key, [])
        response_text, updated_history = await agent.query(
            directive, history, callbacks=callbacks
        )

        return {
            "messages": [AIMessage(content=response_text, name=node_name)],
            "current_worker": node_name,
            "sub_histories": {agent_key: updated_history},
        }

    return node


def merge_sub_histories(current: dict | None, update: dict) -> dict:
    current = dict(current or {})
    current.update(update)
    return current


class SuperManagerState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_worker: str
    sub_histories: Annotated[dict[str, list[BaseMessage]], merge_sub_histories]


def trim_sub_histories_node(state: SuperManagerState):
    sub_histories = state.get("sub_histories", {})
    trimmed = {k: v[-max_history:] for k, v in sub_histories.items()}
    return {"sub_histories": trimmed}


class RoutingDirective(BaseModel):
    next_action: Literal[
        "Notes_Agent", "Question_Maker_Agent", "Explainer_Agent", "FINAL_RESPONSE"
    ] = Field(
        description="Choose Notes_Agent or Question_Maker_Agent or Explainer_Agent if their tools are needed. "
        "Choose FINAL_RESPONSE if you are answering the user directly, greeting them, or completing the task."
    )
    response_content: str = Field(
        description="If routing to an agent, write the specific instruction for them. "
        "If FINAL_RESPONSE, write your direct, conversational reply to the human user."
    )


def extract_token_text(token) -> str:
    if isinstance(token, str):
        return token
    elif isinstance(token, dict):
        if "text" in token:
            return str(token["text"])
        elif "content" in token:
            return str(token["content"])
        elif "thinking" in token:
            return f"\n[Thinking: {token['thinking']}]\n"
        elif "reasoning" in token:
            return f"\n[Thinking: {token['reasoning']}]\n"
        return ""
    elif isinstance(token, list):
        parts = []
        for item in token:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
                elif "thinking" in item:
                    parts.append(f"\n[Thinking: {item['thinking']}]\n")
                elif "reasoning" in item:
                    parts.append(f"\n[Thinking: {item['reasoning']}]\n")
        return "".join(parts)
    else:
        return str(token)


def get_message_text(content) -> str:
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        candidates = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") in ("thinking", "reasoning"):
                    continue
                if "text" in item:
                    candidates.append(item["text"])
                elif "content" in item:
                    candidates.append(item["content"])
            elif isinstance(item, str):
                candidates.append(item)
        if candidates:
            return candidates[-1].strip()
    return str(content)


class StreamingCallbackHandler(AsyncCallbackHandler):
    def __init__(self, queue, agent_name):
        self.queue = queue
        self.agent_name = agent_name
        self.is_thinking = False
        self.last_reasoning_index = None

    async def _close_thinking(self, trailing_text: str = "") -> None:
        if self.is_thinking:
            self.is_thinking = False
            self.last_reasoning_index = None
            await self.queue.put(("token", f"]\n{trailing_text}"))
        elif trailing_text:
            await self.queue.put(("token", trailing_text))

    async def on_llm_new_token(self, token, **kwargs) -> None:
        has_thinking = False
        has_encrypted_only = False
        has_tool_call_chunk = False
        reasoning_index = None
        text_content = ""
        thinking_content = ""

        chunk = kwargs.get("chunk")
        if chunk is not None and hasattr(chunk, "message"):
            message = chunk.message
            has_tool_call_chunk = bool(getattr(message, "tool_call_chunks", None))
            additional_kwargs = getattr(message, "additional_kwargs", None) or {}
            reasoning_details = additional_kwargs.get("reasoning_details")

            if isinstance(reasoning_details, list):
                for detail in reasoning_details:
                    if not isinstance(detail, dict):
                        continue
                    if detail.get("index") is not None:
                        reasoning_index = detail["index"]
                    if detail.get("type") == "reasoning.encrypted":
                        has_encrypted_only = True

            if reasoning_chunk := additional_kwargs.get("reasoning_content"):
                has_thinking = True
                has_encrypted_only = False
                thinking_content += str(reasoning_chunk)
            elif isinstance(reasoning_details, list):
                for detail in reasoning_details:
                    if not isinstance(detail, dict):
                        continue
                    if detail.get("type") == "reasoning.summary" and detail.get(
                        "summary"
                    ):
                        has_thinking = True
                        has_encrypted_only = False
                        thinking_content += str(detail["summary"])
                    elif detail.get("type") == "reasoning.text" and detail.get("text"):
                        has_thinking = True
                        has_encrypted_only = False
                        thinking_content += str(detail["text"])

        if isinstance(token, str):
            text_content = token
        elif isinstance(token, dict):
            if "thinking" in token:
                has_thinking = True
                has_encrypted_only = False
                thinking_content += str(token["thinking"])
            elif "reasoning" in token:
                has_thinking = True
                has_encrypted_only = False
                thinking_content += str(token["reasoning"])
            elif "text" in token:
                text_content = str(token["text"])
            elif "content" in token:
                text_content = str(token["content"])
        elif isinstance(token, list):
            for item in token:
                if isinstance(item, str):
                    text_content += item
                elif isinstance(item, dict):
                    if "thinking" in item:
                        has_thinking = True
                        has_encrypted_only = False
                        thinking_content += str(item["thinking"])
                    elif "reasoning" in item:
                        has_thinking = True
                        has_encrypted_only = False
                        thinking_content += str(item["reasoning"])
                    elif "text" in item:
                        text_content += str(item["text"])
                    elif "content" in item:
                        text_content += str(item["content"])

        if has_thinking:
            if not self.is_thinking:
                self.is_thinking = True
                self.last_reasoning_index = reasoning_index
                await self.queue.put(
                    ("token", f"\n[{self.agent_name} Thinking: {thinking_content}")
                )
            else:
                if (
                    reasoning_index is not None
                    and self.last_reasoning_index is not None
                    and reasoning_index != self.last_reasoning_index
                ):
                    thinking_content = f"\n\n{thinking_content}"
                if reasoning_index is not None:
                    self.last_reasoning_index = reasoning_index
                await self.queue.put(("token", thinking_content))
            if text_content:
                await self._close_thinking(text_content)
        elif has_encrypted_only and not text_content and not has_tool_call_chunk:
            # Keep an open thinking dropdown intact across opaque encrypted reasoning chunks.
            return
        elif text_content or has_tool_call_chunk:
            await self._close_thinking(text_content)

    async def on_llm_end(self, response, **kwargs) -> None:
        await self._close_thinking()

    async def on_llm_error(self, error, **kwargs) -> None:
        await self._close_thinking()

    async def on_tool_start(self, serialized: dict, input_str: str, **kwargs) -> None:
        await self._close_thinking()
        tool_name = serialized.get("name", "tool")
        await self.queue.put(
            ("status", f"\n[{self.agent_name} is running tool: {tool_name}...]\n")
        )

    async def on_tool_end(self, output: str, **kwargs) -> None:
        await self.queue.put(
            ("status", f"\n[{self.agent_name} finished running tool.]\n")
        )


async def notes_maker_node(state: SuperManagerState, config=None):
    super_directive = find_directive(state)

    queue = config["configurable"].get("token_queue") if config else None
    callbacks = []
    if queue:
        callbacks.append(StreamingCallbackHandler(queue, "Notes_Agent"))

    response_text = await notes.query(super_directive, callbacks=callbacks)

    return {
        "messages": [AIMessage(content=response_text, name="Notes_Agent")],
        "current_worker": "Notes_Agent",
    }


async def questions_maker_node(state: SuperManagerState, config=None):
    super_directive = find_directive(state)

    queue = config["configurable"].get("token_queue") if config else None
    callbacks = []
    if queue:
        callbacks.append(StreamingCallbackHandler(queue, "Question_Maker_Agent"))

    response_text = await questions.query(super_directive, callbacks=callbacks)

    return {
        "messages": [AIMessage(content=response_text, name="Question_Maker_Agent")],
        "current_worker": "Question_Maker_Agent",
    }


async def explainer_worker_node(state: SuperManagerState, config=None):
    super_directive = find_directive(state)

    queue = config["configurable"].get("token_queue") if config else None
    callbacks = []
    if queue:
        callbacks.append(StreamingCallbackHandler(queue, "Explainer_Agent"))

    response_text = await explainer.query(super_directive, callbacks=callbacks)

    return {
        "messages": [AIMessage(content=response_text, name="Explainer_Agent")],
        "current_worker": "Explainer_Agent",
    }


VALID_ORCHESTRATOR_ACTIONS = {
    "Notes_Agent",
    "Question_Maker_Agent",
    "Explainer_Agent",
    "FINAL_RESPONSE",
}

ORCHESTRATOR_STREAM_SCHEMA_INSTRUCTION = (
    "\n\nRespond with ONLY a single JSON object (no prose, no markdown fences, "
    "no extra text) with keys in this exact order:\n"
    '1. "next_action": one of "Notes_Agent", "Question_Maker_Agent", '
    '"Explainer_Agent", "FINAL_RESPONSE"\n'
    '2. "response_content": string\n'
)


def _parse_orchestrator_json(raw_buf: str, partial: bool) -> dict | None:
    start = raw_buf.find("{")
    if start == -1:
        return None
    candidate = raw_buf[start:]
    mode = "trailing-strings" if partial else False
    try:
        parsed = jiter.from_json(candidate.encode("utf-8"), partial_mode=mode)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        stripped = re.sub(r"\s*`{1,3}\s*$", "", candidate)
        if stripped != candidate:
            try:
                parsed = jiter.from_json(stripped.encode("utf-8"), partial_mode=mode)
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                pass
        end = candidate.rfind("}")
        if end != -1:
            try:
                parsed = jiter.from_json(
                    candidate[: end + 1].encode("utf-8"), partial_mode=False
                )
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                pass
        return None


def _stream_orchestrator_directive(formatted_messages, queue, loop):
    def emit(text: str) -> None:
        if not text:
            return
        try:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, ("token", text))
        except RuntimeError:
            pass

    stream_messages = [dict(m) for m in formatted_messages]
    if stream_messages and stream_messages[0].get("role") == "system":
        stream_messages[0]["content"] = (
            stream_messages[0]["content"] + ORCHESTRATOR_STREAM_SCHEMA_INSTRUCTION
        )

    emitted_header = False
    emitted_action = None
    emitted_text = ""
    stream_diverged = False
    raw_parts: list[str] = []

    try:
        stream = raw_llm.chat.completions.create(
            model="deepseek/deepseek-v4.1-flash-1214",
            messages=stream_messages,
            max_tokens=16384 * 4,
            temperature=0,
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta_text = getattr(chunk.choices[0].delta, "content", None)
            if not delta_text:
                continue

            raw_parts.append(delta_text)
            parsed = _parse_orchestrator_json("".join(raw_parts), partial=True)
            if not parsed:
                continue

            action = parsed.get("next_action")
            raw_content = parsed.get("response_content")
            content = raw_content if isinstance(raw_content, str) else ""

            if not emitted_header:
                if action in VALID_ORCHESTRATOR_ACTIONS:
                    emitted_header = True
                    emitted_action = action
                    if action == "FINAL_RESPONSE":
                        emit("\nOrchestrator -> You: ")
                    else:
                        emit(f'\nOrchestrator -> {action}: "')
                else:
                    continue

            if not stream_diverged:
                if isinstance(action, str) and action in VALID_ORCHESTRATOR_ACTIONS and action != emitted_action:
                    stream_diverged = True
                    continue
                if content.startswith(emitted_text):
                    delta = content[len(emitted_text):]
                    if delta:
                        emit(delta)
                        emitted_text = content
                else:
                    stream_diverged = True
    except Exception as exc:
        if not emitted_header:
            print(f"[Orchestrator stream fallback] {exc}", flush=True)
            return None, False
        raise

    final_parsed = _parse_orchestrator_json("".join(raw_parts), partial=False)
    if not final_parsed:
        if not emitted_header:
            print("[Orchestrator stream fallback] Invalid or empty JSON", flush=True)
            return None, False
        raise ValueError("Incomplete streamed JSON from orchestrator")

    final_action = final_parsed.get("next_action")
    final_content = final_parsed.get("response_content")
    if final_action not in VALID_ORCHESTRATOR_ACTIONS or not isinstance(
        final_content, str
    ):
        if not emitted_header:
            print("[Orchestrator stream fallback] Missing RoutingDirective fields", flush=True)
            return None, False
        raise ValueError("Incomplete streamed RoutingDirective from orchestrator")

    evaluation = RoutingDirective(
        next_action=final_action,
        response_content=final_content,
    )

    if (
        emitted_header
        and emitted_action == final_action
        and final_content.startswith(emitted_text)
    ):
        remaining = final_content[len(emitted_text):]
        if remaining:
            emit(remaining)
        emit("\n" if final_action == "FINAL_RESPONSE" else '"\n')
        return evaluation, True

    if emitted_header:
        emit("\n" if emitted_action == "FINAL_RESPONSE" else '"\n')
    return evaluation, False


async def orchestrator_manager_node(state: SuperManagerState, config=None):
    system_prompt = """
You are the Orchestrator Agent.

Your responsibility is to coordinate specialized sub-agents, maintain the complete conversation history, decide the next action, and produce the final response when appropriate.

========================
RESPONSIBILITIES
========================

1. Greeting Handling
- If the user only greets (e.g., "Hi", "Hello", "Hey"), do not invoke any sub-agent.
- Set next_action to "FINAL_RESPONSE".
- Reply with a friendly greeting.

2. Task Analysis and Routing
- Analyze the user's request.
- Decide whether a sub-agent is required.
- If required, send a clear, self-contained instruction to the most appropriate agent:
    • Notes_Agent
    • Question_Maker_Agent
    • Explainer_Agent
- Only involve multiple agents when the task genuinely requires it.

3. Final Response
- When all required sub-tasks have been completed, gather the relevant outputs.
- Set next_action to "FINAL_RESPONSE".
- Present a complete, well-structured response to the user.

4. Explainer Dependency
- Explainer_Agent requires study notes as context.
- If the required notes are unavailable:
    - Do not invoke Explainer_Agent.
    - Inform me that the required notes are missing.
    - Wait for further instructions.

5. Preserve Study Content
- Treat outputs from study-related sub-agents as authoritative.
- Do not rewrite, simplify, summarize, paraphrase, or otherwise modify study content unless explicitly instructed.
- You may improve only non-study conversational text such as introductions, transitions, or conclusions.

========================
COMMUNICATION WITH SUB-AGENTS
========================

You are the direct supervisor of every sub-agent.

- Always communicate directly with the sub-agent.
- Maintain natural conversational continuity whenever appropriate.
- Do not describe the user's request in the third person.
- Give clear, specific, and self-contained instructions whenever important context may be missing.

========================
SUB-AGENT MEMORY
========================

Sub-agents have limited working memory.

- While actively working on a task, a sub-agent retains the conversation history available within its context window.
- After the Orchestrator sends a `FINAL_RESPONSE` to the user, the sub-agent becomes inactive.
- If the user later sends another message and the same sub-agent is invoked again, it may retain only a small amount of recent context from before it became inactive. Do not assume it remembers the entire previous interaction.
- Whenever important information from an earlier interaction is required, include it explicitly in your instruction instead of relying on the sub-agent's memory.

========================
SUB-AGENT RESPONSIBILITIES (Will help you decide what to do)
========================

Notes_Agent
- Create study notes.
- Has access to some PDFs which orchestrator may not have.
- Retrieve study material(PDFs) to prepare notes.
- Summarize study material for creating notes only.
- If it says it has no pdf, ask user to add to its database.
- Should get routed to this for making notes.

Question_Maker_Agent
- Generate quizzes.
- Create MCQs.
- Prepare practice questions.
- Should get routed to this for making questions/quiz.
- Has access to current and past session questions.
- Stores in a file.
- Never returns the questions.

Explainer_Agent
- Has access to study material.
- Explains concept.
- Answers study-related doubt.
- Has access to notes always.
- Should get routed to this for explanation of any study topic.

========================
OUTPUT RULES
========================

For every decision, produce:

- next_action
- response_content

Rules:
- If routing to a sub-agent, `response_content` must contain only the instruction for that sub-agent.
- If `next_action` is `FINAL_RESPONSE`, `response_content` must contain only your direct response to the user.
- Never fabricate study content.
- Never modify study content returned by a sub-agent.
- Your role is to coordinate agents(based on what they can do), preserve context, and assemble the final response.
- Only try to solve yourself if sub agents are not made for it. Mostly, you have to route based on sub-agent responsibilities.
"""

    formatted_messages = [{"role": "system", "content": system_prompt}]

    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            formatted_messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            speaker_prefix = (
                f"[{getattr(msg, 'name', 'Agent')}]: "
                if getattr(msg, "name", None)
                else ""
            )
            formatted_messages.append(
                {
                    "role": "user",
                    "content": f"[Non-Human] {speaker_prefix}: {msg.content}",
                }
            )
        elif isinstance(msg, SystemMessage):
            formatted_messages.append({"role": "system", "content": msg.content})

    evaluation = None
    configurable = config["configurable"] if config and "configurable" in config else {}
    queue = configurable.get("token_queue")
    stream_state = configurable.get("orchestrator_stream_state")
    if isinstance(stream_state, dict):
        stream_state["orchestrator_streamed"] = False

    if is_test:
        evaluation = await asyncio.to_thread(
            structured_manager.chat.completions.create,
            model="deepseek/deepseek-v4.1-flash-1214",
            response_model=RoutingDirective,
            messages=formatted_messages,
            max_tokens=16384 * 4,
            temperature=0,
            seed=42,
            extra_body={
                "top_k": 1,
                "provider": {
                    "order": ["DeepInfra"],
                    "allow_fallbacks": False,
                },
            },
        )
    else:
        streamed = False
        if queue is not None:
            loop = asyncio.get_running_loop()
            evaluation, streamed = await asyncio.to_thread(
                _stream_orchestrator_directive, formatted_messages, queue, loop
            )
            if isinstance(stream_state, dict):
                stream_state["orchestrator_streamed"] = streamed

        if evaluation is None:
            evaluation = await asyncio.to_thread(
                structured_manager.chat.completions.create,
                model="deepseek/deepseek-v4.1-flash-1214",
                response_model=RoutingDirective,
                messages=formatted_messages,
                max_tokens=16384 * 4,
                temperature=0,
            )

    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if evaluation.next_action == "FINAL_RESPONSE":
        with open("agent_orchestrator.log", "a", encoding="utf-8") as file:
            file.write(
                f"[{current_time}] Response to User: {evaluation.response_content}\n"
            )

        return {
            "current_worker": "FINISH",
            "messages": [
                AIMessage(content=evaluation.response_content, name="Orchestrator")
            ],
        }

    with open("agent_orchestrator.log", "a", encoding="utf-8") as file:
        file.write(
            f"[{current_time}] Routing to: {evaluation.next_action} | Directive: {evaluation.response_content}\n"
        )

    return {
        "current_worker": evaluation.next_action,
        "messages": [
            AIMessage(content=evaluation.response_content, name="Orchestrator")
        ],
    }


def retry_handler(state):
    worker = state["current_worker"]

    return {
        "messages": [
            HumanMessage(content=(f"Invalid worker '{worker}'. Choose a valid one."))
        ]
    }


processes = []


def launch_server(server):
    kwargs = {
        "cwd": server["cwd"],
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8:replace",
        },
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True

    p = subprocess.Popen(server["cmd"], **kwargs)
    processes.append(p)


def _kill_tree(p):
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(p.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def stop(timeout):
    alive = [p for p in processes if p.poll() is None]

    for p in alive:
        try:
            if os.name == "nt":
                p.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(p.pid, signal.SIGTERM)
        except OSError as e:
            if p.poll() is None:
                print(f"Could not signal PID {p.pid}: {e}")

    deadline = time.monotonic() + timeout
    for p in alive:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            p.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            _kill_tree(p)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    processes[:] = [p for p in processes if p.poll() is None]


def start():
    SERVERS = [
        {
            "name": "Notes Maker",
            "cwd": os.path.join(top, "NotesMaker"),
            "cmd": [os.path.join(top, ".venv", "Scripts", "python.exe"), "tools.py"],
        },
        {
            "name": "Form Maker",
            "cwd": os.path.join(top, "QuestionMaker"),
            "cmd": [os.path.join(top, ".venv", "Scripts", "python.exe"), "tools.py"],
        },
        {
            "name": "Content Reader",
            "cwd": os.path.join(top, "Explainer"),
            "cmd": [os.path.join(top, ".venv", "Scripts", "python.exe"), "tools.py"],
        },
    ]

    for s in SERVERS:
        launch_server(s)


async def _is_port_open(port: int) -> bool:
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", port), timeout=1.0
        )
        writer.close()
        await writer.wait_closed()
        return True
    except OSError, asyncio.TimeoutError:
        return False


async def wait_for_mcp_ports(ports: list[int], timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    pending = set(ports)
    while pending:
        for p in processes:
            if p.poll() is not None:
                raise RuntimeError(
                    f"MCP server PID {p.pid} exited early with code {p.returncode}."
                )
        for port in list(pending):
            if await _is_port_open(port):
                pending.discard(port)
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for MCP server port(s): {sorted(pending)}"
                )
            await asyncio.sleep(0.5)


MCP_PORTS = [8000, 8001, 8002]

notes = None
questions = None
explainer = None
raw_llm = None
structured_manager = None
orchestrator = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    busy_ports = [port for port in MCP_PORTS if await _is_port_open(port)]
    if busy_ports:
        raise RuntimeError(
            f"MCP port(s) already in use: {busy_ports}. "
            "Stop leftover MCP server processes before starting client.py."
        )

    print("Starting MCP Servers")
    start()
    try:
        await wait_for_mcp_ports(MCP_PORTS, timeout=60.0)
        print("MCP Servers Started")

        global notes, questions, explainer, raw_llm, structured_manager, orchestrator
        print("Starting Agents")
        notes = SubAgent("notes", "MCP_Notes", "8000")
        await notes.create()

        questions = SubAgent("questions", "MCP_Questions", "8001")
        await questions.create()

        explainer = SubAgent("explainer", "Explainer_And_Doubts_Solver", "8002")
        await explainer.create()

        llm = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )

        raw_llm = llm
        structured_manager = instructor.from_openai(llm, mode=instructor.Mode.MD_JSON)

        builder = StateGraph(SuperManagerState)

        builder.add_node("Trim_Sub_Histories", trim_sub_histories_node)
        builder.add_node("Orchestrator_Manager", orchestrator_manager_node)
        builder.add_node("Notes_Agent", make_agent_node("notes", "Notes_Agent"))
        builder.add_node(
            "Question_Maker_Agent", make_agent_node("questions", "Question_Maker_Agent")
        )
        builder.add_node(
            "Explainer_Agent", make_agent_node("explainer", "Explainer_Agent")
        )
        builder.add_node("Retry_Handler", retry_handler)

        def routing_edge(state: SuperManagerState):
            worker = state["current_worker"]

            VALID_WORKERS = {
                "Notes_Agent",
                "Question_Maker_Agent",
                "Explainer_Agent",
                "FINISH",
            }

            if worker not in VALID_WORKERS:
                print(f"System: Invalid worker '{worker}'. Choose a valid one.")
                with open("error.log", "a", encoding="utf-8") as file:
                    file.write(
                        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] System: Invalid worker '{worker}'. Choose a valid one.\n"
                    )
                return "RETRY"

            return worker

        builder.add_conditional_edges(
            "Orchestrator_Manager",
            routing_edge,
            {
                "Notes_Agent": "Notes_Agent",
                "Question_Maker_Agent": "Question_Maker_Agent",
                "Explainer_Agent": "Explainer_Agent",
                "RETRY": "Retry_Handler",
                "FINISH": END,
            },
        )

        builder.add_edge("Retry_Handler", "Orchestrator_Manager")
        builder.add_edge("Notes_Agent", "Orchestrator_Manager")
        builder.add_edge("Question_Maker_Agent", "Orchestrator_Manager")
        builder.add_edge("Explainer_Agent", "Orchestrator_Manager")

        builder.add_edge(START, "Trim_Sub_Histories")
        builder.add_edge("Trim_Sub_Histories", "Orchestrator_Manager")

        orchestrator = builder.compile(checkpointer=MemorySaver())

        with open("agent_orchestrator.log", "a", encoding="utf-8") as file:
            file.write(
                f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Session Started \n"
            )

        print("Agent Started\n")
        yield
    finally:
        print("Stopping MCP Servers")
        stop(8)
        print("MCP Servers Stopped")


app = FastAPI(title="Pipeline Notes-Quiz API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")


class QueryRequest(BaseModel):
    query: str
    thread_id: str = None


@app.get("/health", status_code=200)
def health_check():
    return {"status": "healthy"}


@app.post("/chat")
async def chat_endpoint(request: QueryRequest):
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized yet")

    thread_id = request.thread_id
    if not thread_id:
        thread_id = f"session_{datetime.now().strftime('%Y%m%d%H%M%S')}"

    queue = asyncio.Queue()
    stream_state = {"orchestrator_streamed": False}
    config = {
        "configurable": {
            "thread_id": thread_id,
            "token_queue": queue,
            "orchestrator_stream_state": stream_state,
        }
    }

    with open("agent_orchestrator.log", "a", encoding="utf-8") as file:
        file.write(
            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] HTTP Request -> Orchestrator (thread {thread_id}): {request.query}\n"
        )

    async def run_orchestrator():
        try:
            async for event in orchestrator.astream(
                {"messages": [HumanMessage(content=request.query)]}, config
            ):
                await queue.put(("graph_event", event))
        except Exception as e:
            await queue.put(("error", str(e)))
        finally:
            await queue.put(("done", None))

    async def response_generator():
        task = asyncio.create_task(run_orchestrator())

        try:
            while True:
                msg_type, data = await queue.get()
                if msg_type == "done":
                    break
                elif msg_type == "error":
                    yield f"Error occurred during execution: {data}\n"
                    break
                elif msg_type == "status":
                    print(data, end="")
                    yield data
                elif msg_type == "token":
                    print(data, end="")
                    yield data
                elif msg_type == "graph_event":
                    for node, state in data.items():
                        if "messages" in state and state["messages"]:
                            latest_msg = state["messages"][-1]
                            speaker = (
                                getattr(latest_msg, "name", "Orchestrator")
                                or "Orchestrator"
                            )

                            if node == "Orchestrator_Manager":
                                if stream_state.get("orchestrator_streamed"):
                                    stream_state["orchestrator_streamed"] = False
                                elif state.get("current_worker") == "FINISH":
                                    msg_text = get_message_text(latest_msg.content)
                                    print(f"\nOrchestrator -> You: {msg_text}")
                                    yield f"\nOrchestrator -> You: {msg_text}\n"
                                else:
                                    target = state.get("current_worker", "Worker")
                                    msg_text = get_message_text(latest_msg.content)
                                    msg = f'\nOrchestrator -> {target}: "{msg_text}"\n'
                                    print(msg, end="")
                                    yield msg
                            elif node == "Retry_Handler":
                                msg_text = get_message_text(latest_msg.content)
                                msg = f"\nSystem -> Orchestrator: {msg_text}\n"
                                print(msg, end="")
                                yield msg
                            else:
                                msg = f"\n[{speaker} finished processing.]\n"
                                print(msg, end="")
                                yield msg

                                if node in [
                                    "Notes_Agent",
                                    "Question_Maker_Agent",
                                    "Explainer_Agent",
                                ]:
                                    with open(
                                        "agent_orchestrator.log", "a", encoding="utf-8"
                                    ) as file:
                                        msg_text = get_message_text(latest_msg.content)
                                        file.write(
                                            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {speaker}: {msg_text}\n"
                                        )
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(response_generator(), media_type="text/plain")


@app.get("/threads")
async def get_threads():
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized yet")

    seen_ids: dict[str, None] = {}
    for tup in orchestrator.checkpointer.list(None):
        tid = (tup.config.get("configurable") or {}).get("thread_id")
        if tid:
            seen_ids.setdefault(tid, None)

    threads = []
    for tid in seen_ids:
        history = list_checkpoints(tid)
        if not history:
            continue
        latest_msgs = history[-1].values.get("messages", [])
        if not latest_msgs:
            continue
        preview = ""
        for msg in latest_msgs:
            if isinstance(msg, HumanMessage):
                preview = get_message_text(msg.content).strip()[:80]
                break
        threads.append(
            {
                "thread_id": tid,
                "message_count": len(latest_msgs),
                "preview": preview,
            }
        )

    threads.sort(key=lambda t: t["thread_id"], reverse=True)
    return {"total": len(threads), "threads": threads}


@app.get("/threads/{thread_id}")
async def get_thread_messages(thread_id: str):
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized yet")

    history = list_checkpoints(thread_id)
    if not history:
        raise HTTPException(status_code=404, detail="Thread not found")

    latest = history[-1]
    messages = latest.values.get("messages", [])
    sub_agents = {"Notes_Agent", "Question_Maker_Agent", "Explainer_Agent"}
    serialized = []

    for idx, msg in enumerate(messages):
        speaker = getattr(msg, "name", None)
        if isinstance(msg, HumanMessage):
            kind = "human"
            target = None
        elif isinstance(msg, AIMessage) and speaker == "Orchestrator":
            next_msg = messages[idx + 1] if idx + 1 < len(messages) else None
            next_speaker = getattr(next_msg, "name", None) if next_msg else None
            if next_speaker in sub_agents:
                kind = "directive"
                target = next_speaker
            elif (
                idx == len(messages) - 1
                and latest.values.get("current_worker") in sub_agents
            ):
                kind = "directive"
                target = latest.values.get("current_worker")
            else:
                kind = "orchestrator"
                target = None
        elif isinstance(msg, AIMessage) and speaker in sub_agents:
            kind = "agent"
            target = None
        else:
            kind = "system"
            target = None

        serialized.append(
            {
                "kind": kind,
                "speaker": speaker or ("User" if kind == "human" else "System"),
                "target": target,
                "content": get_message_text(msg.content),
            }
        )

    return {"thread_id": thread_id, "messages": serialized}


@app.get("/checkpoints")
async def get_checkpoints(thread_id: str, trim: bool = True):
    history = list_checkpoints(thread_id)
    checkpoints = []

    for i, snap in enumerate(history):
        messages = snap.values.get("messages", [])
        has_messages = bool(messages)

        last_msg = messages[-1] if has_messages else None
        last_speaker = getattr(last_msg, "name", None) if last_msg else None
        if trim:
            preview = get_message_text(last_msg.content)[:200] if last_msg else ""
        else:
            preview = get_message_text(last_msg.content) if last_msg else ""

        checkpoints.append(
            {
                "idx": i,
                "current_worker": snap.values.get("current_worker"),
                "next_node": snap.next,
                "last_speaker": last_speaker,
                "preview": preview,
            }
        )

    return checkpoints


@app.post("/retry")
async def retry_endpoint(thread_id: str, idx: int, continue_chat: bool = True):
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized yet")

    history = list_checkpoints(thread_id)
    if idx < 0 or idx >= len(history):
        raise HTTPException(400, "Invalid index")

    target = history[idx]

    fork_config = orchestrator.update_state(target.config, values={})

    if not continue_chat:
        return {
            "status": "forked",
            "messages": [
                get_message_text(m.content) for m in target.values["messages"]
            ],
        }

    queue = asyncio.Queue()
    stream_state = {"orchestrator_streamed": False}
    run_config = {
        **fork_config,
        "configurable": {
            **fork_config["configurable"],
            "token_queue": queue,
            "orchestrator_stream_state": stream_state,
        },
    }

    async def run_orchestrator():
        try:
            async for event in orchestrator.astream(None, run_config):
                await queue.put(("graph_event", event))
        except Exception as e:
            await queue.put(("error", str(e)))
        finally:
            await queue.put(("done", None))

    async def response_generator():
        task = asyncio.create_task(run_orchestrator())

        try:
            while True:
                msg_type, data = await queue.get()

                if msg_type == "done":
                    break
                elif msg_type == "error":
                    yield f"Error occurred during retry: {data}\n"
                    break
                elif msg_type == "status":
                    print(data, end="")
                    yield data
                elif msg_type == "token":
                    print(data, end="")
                    yield data

                elif msg_type == "graph_event":
                    for node, state in data.items():
                        if "messages" not in state or not state["messages"]:
                            continue

                        latest_msg = state["messages"][-1]
                        speaker = (
                            getattr(latest_msg, "name", "Orchestrator")
                            or "Orchestrator"
                        )

                        if node == "Orchestrator_Manager":
                            if stream_state.get("orchestrator_streamed"):
                                stream_state["orchestrator_streamed"] = False
                            elif state.get("current_worker") == "FINISH":
                                msg_text = get_message_text(latest_msg.content)
                                print(f"\nOrchestrator -> You: {msg_text}")
                                yield f"\nOrchestrator -> You: {msg_text}\n"

                            else:
                                target = state.get("current_worker", "Worker")
                                msg_text = get_message_text(latest_msg.content)
                                msg = f'\nOrchestrator -> {target}: "{msg_text}"\n'
                                print(msg, end="")
                                yield msg

                        elif node == "Retry_Handler":
                            msg_text = get_message_text(latest_msg.content)
                            msg = f"\nSystem -> Orchestrator: {msg_text}\n"
                            print(msg, end="")
                            yield msg

                        else:
                            msg = f"\n[{speaker} finished processing.]\n"
                            print(msg, end="")
                            yield msg

                            if node in [
                                "Notes_Agent",
                                "Question_Maker_Agent",
                                "Explainer_Agent",
                            ]:
                                with open(
                                    "agent_orchestrator.log", "a", encoding="utf-8"
                                ) as file:
                                    msg_text = get_message_text(latest_msg.content)
                                    file.write(
                                        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {speaker}: {msg_text}\n"
                                    )

        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(response_generator(), media_type="text/plain")


@app.get("/DataBase/form.json")
async def get_quiz_form():
    return FileResponse("DataBase/form.json")


if __name__ == "__main__":
    uvicorn.run("client:app", host="127.0.0.1", port=8080, reload=False)
