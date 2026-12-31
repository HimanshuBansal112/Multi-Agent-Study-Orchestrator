import re
import os
import signal
import subprocess
from pathlib import Path
import shutil
import time
import requests
from dotenv import load_dotenv
import pymupdf
import json
from md import ScientificHTMLExtractor


class TestFailed(Exception):
    """Used when Test Case fails"""

    pass


loaded = load_dotenv(dotenv_path="../DataBase/.env")
if not loaded:
    raise FileNotFoundError("Could not find ../DataBase/.env")

decision_fail_prob = 0.25
decision_pass_prob = 0.75
decision_model = "subquadratic/subq-snap-1.3"

tool_to_sub_agents = {
    "Find_materials": ["Notes_Agent"],
    "Reads_materials": ["Notes_Agent"],
    "Update_notes": ["Notes_Agent"],
    "insert_relative_to_content": ["Notes_Agent"],
    "Reads_notes": ["Notes_Agent", "Question_Maker_Agent"],
    "check_remaining": ["Question_Maker_Agent"],
    "count_generated": ["Question_Maker_Agent"],
    "add_mcq": ["Question_Maker_Agent"],
    "add_multi_choice": ["Question_Maker_Agent"],
    "add_blank": ["Question_Maker_Agent"],
    "retreive_question": ["Question_Maker_Agent"],
    "Load_embedding": ["Explainer_Agent"],
    "Search_material": ["Explainer_Agent"],
}

total_sub_agents = {"Notes_Agent", "Question_Maker_Agent", "Explainer_Agent"}

processes = []
top = str((Path(__file__).parent.parent).resolve())
backup_path = os.path.join(top, "backup")
database_path = os.path.join(top, "DataBase")
backup_database_env_path = os.path.join(top, "backup", "DataBase", ".env")
backup_database_path = os.path.join(top, "backup", "DataBase")
test_case_data_path = os.path.join(top, "tests", "test-cases-data")
test_case_output_path = os.path.join(top, "tests", "output")
os.makedirs(database_path, exist_ok=True)

assert os.path.isdir(test_case_data_path), f"{test_case_data_path} not found"


def launch_server(server):
    log_path = os.path.join(server["cwd"], "client_test.log")
    with open(log_path, "wb") as log_file:
        kwargs = {
            "cwd": server["cwd"],
            "stdin": subprocess.DEVNULL,
            "stdout": log_file,
            "stderr": subprocess.STDOUT,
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
    return log_path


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
        except ProcessLookupError, OSError:
            pass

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
    SERVER = {
        "name": "Notes Maker",
        "cwd": top,
        "cmd": [os.path.join(top, ".venv", "Scripts", "python.exe"), "client.py"],
    }
    launch_server(SERVER)


def wait_for_server(interval: int):
    while True:
        for p in processes:
            if p.poll() is not None:
                raise RuntimeError(
                    f"client.py PID {p.pid} exited early with code {p.returncode}. "
                    "Check client_test.log."
                )
        try:
            response = requests.get("http://127.0.0.1:8080/health", timeout=2)
            if response.status_code == 200:
                print("FastAPI server is ready!")
                break
        except requests.exceptions.RequestException:
            pass

        print(f"Waiting for server at http://127.0.0.1:8080/health...")
        time.sleep(interval)


def pdf_to_text(file_path: str) -> str:
    with pymupdf.open(file_path) as doc:
        return "\n\n".join(
            f"--- Page {i + 1} ---\n{page.get_text('text')}"
            for i, page in enumerate(doc)
        )


def prepare_for_decision(
    checkpoint: list[dict],
    eval_questions: list[dict],
    eval_inputs: list[str],
    query: str,
):
    questions = {}
    for q in eval_questions:
        if isinstance(q, dict) and "id" in q and "prompt" in q:
            q_id = q["id"]
            questions[q_id] = {"type": "noul", "instructions": q["prompt"]}
            if isinstance(q.get("criteria"), dict):
                questions[q_id]["criteria"] = q["criteria"]
        else:
            raise ValueError(f"Each eval question needs 'id' and 'prompt': {q!r}")

    payload = {
        "questions": questions,
        "state": {"query": query},
    }

    if "pdf" in eval_inputs:
        pdf = pdf_to_text("../DataBase/lecture notes/input.pdf")
        payload["state"]["pdf"] = pdf

    if "notes" in eval_inputs:
        with open("../DataBase/notes.html", "r", encoding="utf-8") as file:
            payload["state"]["notes"] = file.read()
            extractor = ScientificHTMLExtractor()
            payload["state"]["notes"] = extractor.extract(payload["state"]["notes"])

    if "form" in eval_inputs:
        with open("../DataBase/form.json", "r", encoding="utf-8") as f:
            payload["state"]["quiz_form"] = json.load(f)

    if "response" in eval_inputs:
        payload["state"]["response"] = checkpoint[-1]["preview"]

    return payload


def decision_ai(payload: dict):
    payload["model"] = decision_model
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    response = requests.post(
        "https://openrouter.ai/api/v1/decisions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    if not response.ok:
        raise RuntimeError(
            f"Decisions API HTTP {response.status_code}: {response.text}"
        )
    data = response.json()
    answers = data.get("answers", [])
    if not answers:
        raise TestFailed("Decisions API returned no answers")
    return answers


def eval_questions_criteria(
    checkpoint: list[dict],
    eval_questions: list[dict],
    eval_inputs: list[str],
    query: str,
):
    eval_questions = prepare_for_decision(
        checkpoint, eval_questions, eval_inputs, query
    )
    answers = decision_ai(eval_questions)

    failures = []
    expected_keys = set(eval_questions["questions"].keys())
    actual_keys = set(answers.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise RuntimeError(
            f"Decisions API key mismatch | missing={missing} extra={extra}"
        )

    for q_id, answer in answers.items():
        prob = answer["noul"]
        if prob <= decision_fail_prob:
            failures.append(f"{q_id} has failed ({prob:.1%} is probability of 'pass')")
        elif prob < decision_pass_prob:
            failures.append(
                f"{q_id} is ambiguous ({prob:.1%} is probability of 'pass')"
            )
    if failures:
        raise TestFailed("\n\n".join(failures))


def invoke_ai(message: str):
    payload = {"query": message, "thread_id": "constant-and-restart-resets-it"}
    thread_payload = {"thread_id": "constant-and-restart-resets-it", "trim": False}
    parts = []
    with requests.post(
        "http://127.0.0.1:8080/chat", json=payload, stream=True, timeout=(5, 180)
    ) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            if chunk:
                parts.append(chunk)

    thread_response = requests.get(
        "http://127.0.0.1:8080/checkpoints", params=thread_payload
    )
    thread_response.raise_for_status()

    return {"Response": "".join(parts), "Raw Checkpoint": thread_response.json()}


def sub_agents_verify(
    checkpoint_data: list[dict],
    allowed_sub_agents: set[str],
    expected_sub_agents: set[str],
):
    restricted_sub_agent = total_sub_agents - allowed_sub_agents
    for cursor in checkpoint_data:
        if cursor["current_worker"] in restricted_sub_agent:
            raise TestFailed(f"Invalid Sub Agent {cursor['current_worker']} Found")
        if cursor["current_worker"] in expected_sub_agents:
            expected_sub_agents.remove(cursor["current_worker"])
    if expected_sub_agents:
        raise TestFailed(f"{expected_sub_agents} sub agent(s) were not used")


def sub_agents_route_verify(checkpoint_data: list[dict], route: list[str]):
    agents_ordered = []
    l = len(route)

    for cursor in checkpoint_data:
        worker = cursor["current_worker"]
        if worker in total_sub_agents and (
            not agents_ordered or agents_ordered[-1] != worker
        ):
            agents_ordered.append(worker)

    for i in range(0, len(agents_ordered) - l + 1):
        if agents_ordered[i : i + l] == route:
            return

    raise TestFailed("Sub Agents not found in same order")


def tool_verify(response: str, expected_tools: list[str]):
    if not expected_tools:
        if re.search(r"\[[^\[\]]+? is running tool: [^\[\]]+?\.\.\.\]", response):
            raise TestFailed("Expected no tools, but tool(s) were used")
        return

    match_str = ""
    for tool in expected_tools:
        valid_agents = tool_to_sub_agents[tool]
        if match_str:
            match_str += r".*?"
        match_str += "("
        match_str += rf"(\[{valid_agents[0]} is running tool: {tool}\.\.\.\])"
        for i in range(1, len(valid_agents)):
            match_str += rf"|(\[{valid_agents[i]} is running tool: {tool}\.\.\.\])"
        match_str += ")"
    if not (bool(re.search(match_str, response, re.DOTALL))):
        raise TestFailed(
            "Tool(s) were not used and/or tool(s) are not in correct order"
        )


def tool_count_verify(response: str, expected_tool_counts: dict):
    failures = []
    for tool, counts in expected_tool_counts.items():
        valid_agents = tool_to_sub_agents[tool]
        match_str = rf"(\[{valid_agents[0]} is running tool: {tool}\.\.\.\])"
        for i in range(1, len(valid_agents)):
            match_str += rf"|(\[{valid_agents[i]} is running tool: {tool}\.\.\.\])"
        found_count = len(re.findall(match_str, response))
        if found_count != counts:
            failures.append(
                f"{tool} should have run {counts} times but ran {found_count} times"
            )
    if failures:
        raise TestFailed("\n\n".join(failures))


def execute_and_verify(test_case):
    start()
    wait_for_server(5)
    output = invoke_ai(test_case["query"])
    sub_agents_verify(
        output["Raw Checkpoint"],
        set(test_case["acceptable_agents"]),
        set(test_case["expected_agents"]),
    )
    if test_case["expected_route_sequence"]:
        sub_agents_route_verify(
            output["Raw Checkpoint"], test_case["expected_route_sequence"]
        )
    tool_verify(output["Response"], test_case["expected_tools_hint"])
    if test_case["expected_tool_counts"]:
        tool_count_verify(output["Response"], test_case["expected_tool_counts"])
    eval_questions_criteria(
        output["Raw Checkpoint"],
        test_case["eval_questions"],
        test_case["eval_inputs"],
        test_case["query"],
    )


def run_test(test_case):
    print("Starting Tests...")
    if os.path.exists(backup_database_path) or (
        os.path.isdir(backup_path) and os.listdir(backup_path)
    ):
        raise RuntimeError(
            "Older backuped database exists. Recover it before proceeding"
        )
    os.makedirs(backup_path, exist_ok=True)
    shutil.move(database_path, backup_path)
    result = None
    try:
        if test_case["test-folder"] and test_case["depends-on"]:
            raise TestFailed(
                'Invalid Test Case found with two folders "depends-on" and "test-folder"'
            )

        case_folder = None
        if test_case["test-folder"]:
            case_folder = os.path.join(
                test_case_data_path, test_case["test-folder"], "DataBase"
            )
        elif test_case["depends-on"]:
            case_folder = os.path.join(
                test_case_output_path, test_case["depends-on"], "DataBase"
            )

        case_output_folder = os.path.join(
            test_case_output_path, test_case["id"], "DataBase"
        )
        if os.path.isdir(case_output_folder):
            shutil.rmtree(case_output_folder)

        if case_folder is not None and not os.path.isdir(case_folder):
            raise TestFailed(f"Input folder with path {case_folder} not found")

        if case_folder is not None:
            shutil.copytree(case_folder, database_path)
        else:
            os.makedirs(database_path, exist_ok=True)

        for db_file in ("chats.sqlite", "chats.sqlite-wal", "chats.sqlite-shm"):
            db_file_path = os.path.join(database_path, db_file)
            if os.path.isfile(db_file_path):
                os.remove(db_file_path)

        shutil.copy2(backup_database_env_path, database_path)
        execute_and_verify(test_case)
        result = f"Test Case {test_case['id']} passed"
    except TestFailed as e:
        result = f"Test Case {test_case['id']} failed due to {e}"
        case_output_folder = os.path.join(
            test_case_output_path, "failed", test_case["id"], "DataBase"
        )
    finally:
        print("Stopping Tests...")
        stop(20)
        shutil.copytree(database_path, case_output_folder, dirs_exist_ok=True)
        if os.path.isdir(backup_database_path):
            if os.path.isdir(database_path):
                shutil.rmtree(database_path)
            shutil.move(backup_database_path, top)
        if os.path.isdir(backup_path) and not os.listdir(backup_path):
            shutil.rmtree(backup_path)
        print("Stopped Tests...")
    if result:
        return result


def log_and_test(test_case):
    output = run_test(test_case)
    if output:
        print(output)
        with open("tests.log", "a", encoding="utf-8") as file:
            file.write(f"{output}\n")


if __name__ == "__main__":
    with open("tests.log", "w", encoding="utf-8") as file:
        file.write(f"")
    with open("test.json", "r", encoding="utf-8") as file:
        test_cases = json.load(file)
    for test_case in test_cases["test_cases"]:
        log_and_test(test_case)
    shutil.rmtree(test_case_output_path)
