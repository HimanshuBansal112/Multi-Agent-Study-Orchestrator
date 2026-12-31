import re

import jiter
from langchain_core.callbacks import AsyncCallbackHandler

from config import (
    ORCHESTRATOR_STREAM_SCHEMA_INSTRUCTION,
    VALID_ORCHESTRATOR_ACTIONS,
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
        self.traces: list[dict[str, str]] = []
        self._pending_tools: dict = {}

    async def _emit(self, item: tuple[str, str]) -> None:
        if self.queue is not None:
            await self.queue.put(item)

    async def _close_thinking(self, trailing_text: str = "") -> None:
        if self.is_thinking:
            self.is_thinking = False
            self.last_reasoning_index = None
            if (
                self.traces
                and self.traces[-1]["kind"] == "thinking"
                and not self.traces[-1]["content"].strip()
            ):
                self.traces.pop()
            await self._emit(("token", f"]\n{trailing_text}"))
        elif trailing_text:
            await self._emit(("token", trailing_text))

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
                self.traces.append({"kind": "thinking", "content": thinking_content})
                await self._emit(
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
                if self.traces and self.traces[-1]["kind"] == "thinking":
                    self.traces[-1]["content"] += thinking_content
                else:
                    self.traces.append(
                        {"kind": "thinking", "content": thinking_content}
                    )
                await self._emit(("token", thinking_content))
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

    def _pop_pending_tool(self, run_id) -> dict[str, str] | None:
        if run_id is not None:
            return self._pending_tools.pop(run_id, None)
        for entry in reversed(self.traces):
            if entry["kind"] == "tool":
                return entry
        return None

    async def _fail_tool(self, run_id) -> None:
        if run_id is not None and run_id not in self._pending_tools:
            return
        entry = self._pop_pending_tool(run_id)
        if entry is not None:
            entry["kind"] = "tool_error"
            tool_name = entry["content"]
        else:
            tool_name = "tool"
        await self._emit(
            ("status", f"\n[{self.agent_name} tool failed: {tool_name}]\n")
        )

    async def on_tool_start(self, serialized: dict, input_str: str, **kwargs) -> None:
        await self._close_thinking()
        tool_name = serialized.get("name", "tool")
        entry = {"kind": "tool", "content": tool_name}
        self.traces.append(entry)
        run_id = kwargs.get("run_id")
        if run_id is not None:
            self._pending_tools[run_id] = entry
        await self._emit(
            ("status", f"\n[{self.agent_name} is running tool: {tool_name}...]\n")
        )

    async def on_tool_end(self, output: str, **kwargs) -> None:
        run_id = kwargs.get("run_id")
        if getattr(output, "status", None) == "error":
            await self._fail_tool(run_id)
            return
        if run_id is not None:
            self._pending_tools.pop(run_id, None)
        await self._emit(
            ("status", f"\n[{self.agent_name} finished running tool.]\n")
        )

    async def on_tool_error(self, error, **kwargs) -> None:
        await self._fail_tool(kwargs.get("run_id"))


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


def _stream_orchestrator_directive(
    formatted_messages, queue, loop, raw_llm, response_model
):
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
                if (
                    isinstance(action, str)
                    and action in VALID_ORCHESTRATOR_ACTIONS
                    and action != emitted_action
                ):
                    stream_diverged = True
                    continue
                if content.startswith(emitted_text):
                    delta = content[len(emitted_text) :]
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
            print(
                "[Orchestrator stream fallback] Missing RoutingDirective fields",
                flush=True,
            )
            return None, False
        raise ValueError("Incomplete streamed RoutingDirective from orchestrator")

    evaluation = response_model(
        next_action=final_action,
        response_content=final_content,
    )

    if (
        emitted_header
        and emitted_action == final_action
        and final_content.startswith(emitted_text)
    ):
        remaining = final_content[len(emitted_text) :]
        if remaining:
            emit(remaining)
        emit("\n" if final_action == "FINAL_RESPONSE" else '"\n')
        return evaluation, True

    if emitted_header:
        emit("\n" if emitted_action == "FINAL_RESPONSE" else '"\n')
    return evaluation, False
