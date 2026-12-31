import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from agents import init_runtime
from config import MCP_PORTS, path
from mcp_servers import _is_port_open, start, stop, wait_for_mcp_ports
from streaming import get_message_text

orchestrator = None


async def list_checkpoints(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    history = [snap async for snap in orchestrator.aget_state_history(config)]
    history.reverse()
    return history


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

        os.makedirs(path, exist_ok=True)
        db_path = os.path.join(path, "chats.sqlite")
        async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
            await checkpointer.setup()

            global orchestrator
            orchestrator = await init_runtime(checkpointer)

            with open("agent_orchestrator.log", "a", encoding="utf-8") as file:
                file.write(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Session Started \n"
                )

            print("Agent Started\n")
            try:
                yield
            finally:
                orchestrator = None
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
    async for tup in orchestrator.checkpointer.alist(None):
        tid = (tup.config.get("configurable") or {}).get("thread_id")
        if tid:
            seen_ids.setdefault(tid, None)

    threads = []
    for tid in seen_ids:
        history = await list_checkpoints(tid)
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

    history = await list_checkpoints(thread_id)
    if not history:
        raise HTTPException(status_code=404, detail="Thread not found")

    latest = history[-1]
    messages = latest.values.get("messages", [])
    agent_traces = latest.values.get("agent_traces", {}) or {}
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
            msg_id = getattr(msg, "id", None)
            for trace in agent_traces.get(msg_id, []) if msg_id else ():
                serialized.append(
                    {
                        "kind": trace["kind"],
                        "speaker": speaker,
                        "target": None,
                        "content": trace["content"],
                    }
                )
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
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized yet")

    history = await list_checkpoints(thread_id)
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

    history = await list_checkpoints(thread_id)
    if idx < 0 or idx >= len(history):
        raise HTTPException(400, "Invalid index")

    target = history[idx]

    fork_config = await orchestrator.aupdate_state(target.config, values={})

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
