import asyncio
import json
import os
import uuid
from datetime import datetime
from typing import Annotated, Any, Literal, Sequence

import instructor
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from config import (
    ORCHESTRATOR_SYSTEM_PROMPT,
    is_test,
    max_history,
    sub_agent_prompts,
)
from streaming import StreamingCallbackHandler, _stream_orchestrator_directive

notes = None
questions = None
explainer = None
raw_llm = None
structured_manager = None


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


def merge_sub_histories(current: dict | None, update: dict) -> dict:
    current = dict(current or {})
    current.update(update)
    return current


class SuperManagerState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    current_worker: str
    sub_histories: Annotated[dict[str, list[BaseMessage]], merge_sub_histories]
    agent_traces: Annotated[dict[str, list[dict[str, str]]], merge_sub_histories]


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


def make_agent_node(agent_key: str, node_name: str):
    async def node(state: SuperManagerState, config=None):
        directive = find_directive(state)
        agent = SubAgent.registry[agent_key]

        queue = config["configurable"].get("token_queue") if config else None
        handler = StreamingCallbackHandler(queue, node_name)

        history = state.get("sub_histories", {}).get(agent_key, [])
        response_text, updated_history = await agent.query(
            directive, history, callbacks=[handler]
        )

        ai_msg = AIMessage(id=str(uuid.uuid4()), content=response_text, name=node_name)
        update = {
            "messages": [ai_msg],
            "current_worker": node_name,
            "sub_histories": {agent_key: updated_history},
        }
        if handler.traces:
            update["agent_traces"] = {ai_msg.id: handler.traces}
        return update

    return node


def trim_sub_histories_node(state: SuperManagerState):
    sub_histories = state.get("sub_histories", {})
    trimmed = {k: v[-max_history:] for k, v in sub_histories.items()}
    return {"sub_histories": trimmed}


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


async def orchestrator_manager_node(state: SuperManagerState, config=None):
    formatted_messages = [{"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT}]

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
                _stream_orchestrator_directive,
                formatted_messages,
                queue,
                loop,
                raw_llm,
                RoutingDirective,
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


async def init_runtime(checkpointer):
    global notes, questions, explainer, raw_llm, structured_manager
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

    return builder.compile(checkpointer=checkpointer)
