import json
import os
from pathlib import Path
import re
import shutil
import zipfile
from typing import Any

import copilot_adapter
import paths
from extractor_logger import logger
from trajectory import TURN_END, Step
from trajectory_adapters import Adapter, ClaudeAdapter, CopilotAdapter, GoogleAdapter, OpenAIAdapter



TS_PREFIX = re.compile(r"^\S+Z\s+")


def read_agent_artifact(artifacts_dir: Path, run_id, relative_path: str) -> str | None:
    """Read one file out of a run's agent artifact, extracted or zipped.

    `GitHubRepo.extract_agent_stdio_log` unpacks the artifact next to its zip,
    but the zip is the only thing guaranteed to be there, so fall back to
    reading the member straight out of it."""
    artifacts_dir = Path(artifacts_dir)
    for directory in sorted(artifacts_dir.glob(f"artifact_{run_id}_agent_*")):
        candidate = directory / relative_path
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace")

    for archive in sorted(artifacts_dir.glob(f"artifact_{run_id}_agent_*.zip")):
        try:
            with zipfile.ZipFile(archive) as zf:
                return zf.read(relative_path).decode("utf-8", errors="replace")
        except (KeyError, zipfile.BadZipFile):
            continue
    return None


def list_agent_artifact(artifacts_dir: Path, run_id) -> list[str]:
    """Member paths (forward slashes) of a run's agent artifact, extracted or zipped."""
    artifacts_dir = Path(artifacts_dir)
    names: set[str] = set()
    for directory in sorted(artifacts_dir.glob(f"artifact_{run_id}_agent_*")):
        if directory.is_dir():
            names.update(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())
    for archive in sorted(artifacts_dir.glob(f"artifact_{run_id}_agent_*.zip")):
        try:
            with zipfile.ZipFile(archive) as zf:
                names.update(n for n in zf.namelist() if not n.endswith("/"))
        except zipfile.BadZipFile:
            continue
    return sorted(names)


# The agent job's log at the root of the run's log zip. The number is the job's position in the
# run, so it changes between workflows and runs. Root only, and the whole name: step logs
# ("conclusion/7_Download agent output artifact.txt") and agent/system.txt also say "agent".
JOB_LOG_MEMBER = re.compile(r"^\d+_agent\.txt$")
STDIO_LOG = "agent-stdio.log"


def old_job_log_name(run_id) -> str:
    """What the job log was called in logs/ before it kept its own name (`misc/rename_logs.py`)."""
    return f"run_{run_id}_agent_logs.txt"


def old_stdio_log_name(run_id) -> str:
    return f"run_{run_id}_stdio.log"


def find_job_log(run_dir: Path, run_id) -> str | None:
    """The run's agent job log, relative to the run dir: logs/<n>_agent.txt, else the old name; None if absent."""
    try:
        names = os.listdir(Path(run_dir) / "logs")
    except OSError:
        return None
    found = sorted(n for n in names if JOB_LOG_MEMBER.match(n))
    if not found and old_job_log_name(run_id) in names:
        found = [old_job_log_name(run_id)]
    return f"logs/{found[0]}" if found else None


def write_bytes_atomic(target: Path, data: bytes) -> None:
    """Write beside the target and swap in, so an interrupted write can't leave a truncated file."""
    tmp = target.with_name(target.name + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def locate_agent_member(artifacts_dir: Path, run_id, member: str) -> Path | None:
    """The agent artifact `read_agent_artifact` would read `member` out of (same search order),
    as artifacts/<artifact>: the zip's path without `.zip`, which is also the extracted dir's."""
    artifacts_dir = Path(artifacts_dir)
    for directory in sorted(artifacts_dir.glob(f"artifact_{run_id}_agent_*")):
        if (directory / member).is_file():
            return directory
    for archive in sorted(artifacts_dir.glob(f"artifact_{run_id}_agent_*.zip")):
        try:
            with zipfile.ZipFile(archive) as zf:
                zf.getinfo(member)
            return archive.with_name(archive.name[:-len(".zip")])
        except (KeyError, zipfile.BadZipFile):
            continue
    return None


def copy_artifact_member(artifact: Path, member: str, target: Path) -> None:
    """Copy one member of `artifact` (a `locate_agent_member` path) to `target`, byte for byte.

    Binary on both sides, extracted or zipped: a text-mode copy would rewrite line endings on
    Windows and replace invalid UTF-8. Written beside the target and swapped in, so an
    interrupted copy can't leave a truncated file under the real name."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        extracted = artifact / member
        if extracted.is_file():
            shutil.copyfile(extracted, tmp)
        else:
            with zipfile.ZipFile(artifact.with_name(artifact.name + ".zip")) as zf:
                with zf.open(member) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def is_copilot_record(member: str) -> bool:
    """Whether an agent-artifact member is one of the files a Copilot trajectory can be read from."""
    return (member in copilot_adapter.SESSION_LOGS
            or member in (copilot_adapter.RPC_LOG, copilot_adapter.GATEWAY_LOG)
            or bool(copilot_adapter.SESSION_STATE_LOG.match(member))
            or bool(copilot_adapter.PROCESS_LOG.match(member)))


def copy_copilot_sources(run_dir: Path, run_id, sources: list[str]) -> None:
    """Put the agent-artifact files `sources` names (logs/<member>) at those paths, and remove
    record copies it doesn't name: a re-run of the same id reuses the dir. The job log and
    anything else in logs/ that isn't a Copilot record is left alone."""
    run_dir = Path(run_dir)
    logs_dir = run_dir / "logs"
    members = [m for m in (s.removeprefix("logs/") for s in sources) if is_copilot_record(m)]
    for member in members:
        artifact = locate_agent_member(run_dir / "artifacts", run_id, member)
        if artifact is None:
            raise FileNotFoundError(f"{member} is in no agent artifact of run {run_id}")
        copy_artifact_member(artifact, member, logs_dir / member)
    if logs_dir.is_dir():
        for path in [p for p in logs_dir.rglob("*") if p.is_file()]:
            member = path.relative_to(logs_dir).as_posix()
            if is_copilot_record(member) and member not in members:
                path.unlink()


def copilot_source_files(artifacts_dir: Path, run_id, source: str | None,
                         results_source: str | None = None) -> list[str]:
    """The files a Copilot trajectory built from `source` was read from, by the same rules
    `copilot_steps` follows; [] for an unknown source. Given as logs/<member>, relative to the
    run dir: where `copy_copilot_sources` copies them, at their path in the agent artifact. The
    usage file only feeds the iterations' system step, so it isn't one of them."""
    members = list_agent_artifact(artifacts_dir, run_id)
    process_logs = [n for n in members if copilot_adapter.PROCESS_LOG.match(n)]
    # The gateway log is only read alongside the rpc transcript.
    rpc = [copilot_adapter.RPC_LOG, copilot_adapter.GATEWAY_LOG] if copilot_adapter.RPC_LOG in members else []
    if source == copilot_adapter.SOURCE_SESSION:
        session_logs = [n for n in copilot_adapter.SESSION_LOGS if n in members]
        session_logs += [n for n in members if copilot_adapter.SESSION_STATE_LOG.match(n)]
        names = session_logs[:1] + (process_logs if results_source == copilot_adapter.SOURCE_WIRE else [])
    elif source == copilot_adapter.SOURCE_WIRE:
        names = process_logs
    elif source == copilot_adapter.SOURCE_WIRE_RPC:
        names = process_logs + rpc
    elif source == copilot_adapter.SOURCE_RPC:
        names = rpc
    else:
        names = []
    return [f"logs/{n}" for n in names if n in members]


def _has_action(steps: list[Step]) -> bool:
    return any(s.kind == "action" for s in steps)


def copilot_steps(artifacts_dir: Path, run_id) -> tuple[str | None, list[Step], str | None]:
    """(source, steps, results source) from the best Copilot record in the agent artifact.

    The order, and why, is in `copilot_adapter`'s docstring. A source only
    counts if it yields at least one tool call; otherwise the next is tried,
    so a run with no calls anywhere still comes out empty, as before. The
    results source is `wire-requests` when a session trajectory had results
    replaced by what the process log says the model was sent
    (`CopilotAdapter.overlay_results`), else None. Reads only; writes nothing."""
    read = lambda name: read_agent_artifact(artifacts_dir, run_id, name)  # noqa: E731
    members = list_agent_artifact(artifacts_dir, run_id)

    blocks: list[tuple[str, dict]] | None = None

    def wire_blocks() -> list[tuple[str, dict]]:
        nonlocal blocks
        if blocks is None:
            blocks = []
            for name in (n for n in members if copilot_adapter.PROCESS_LOG.match(n)):
                blocks += CopilotAdapter.wire_blocks(read(name) or "")
            blocks.sort(key=lambda block: block[0])  # rotated and per-process logs, in time order
        return blocks

    session_logs = [n for n in copilot_adapter.SESSION_LOGS if n in members]
    session_logs += [n for n in members if copilot_adapter.SESSION_STATE_LOG.match(n)]
    for name in session_logs[:1]:
        steps = CopilotAdapter.parse_session_log(read(name) or "")
        if _has_action(steps):
            results_source = None
            if any(CopilotAdapter.is_request(body) for _, body in wire_blocks()):
                wire = CopilotAdapter.parse_wire_requests(wire_blocks())
                if CopilotAdapter.overlay_results(steps, wire):
                    results_source = copilot_adapter.SOURCE_WIRE
            return copilot_adapter.SOURCE_SESSION, steps, results_source

    rpc = read(copilot_adapter.RPC_LOG)
    gateway = CopilotAdapter.gateway_calls(read(copilot_adapter.GATEWAY_LOG)) if rpc else None

    if any(CopilotAdapter.is_request(body) for _, body in wire_blocks()):
        steps = CopilotAdapter.parse_wire_requests(wire_blocks())
        if _has_action(steps):
            return copilot_adapter.SOURCE_WIRE, steps, None
    turns = CopilotAdapter.wire_turns(wire_blocks())
    if turns:
        steps = CopilotAdapter.merge_turns_with_rpc(turns, rpc, gateway)
        if _has_action(steps):
            return copilot_adapter.SOURCE_WIRE_RPC, steps, None
    if rpc:
        steps = CopilotAdapter.parse_rpc_log(rpc, gateway)
        if _has_action(steps):
            return copilot_adapter.SOURCE_RPC, steps, None
    return None, [], None


class TrajectoryExtractor:
    def __init__(self, data, *, repo_owner: str, repo_name: str, workflow_name: str, display_name: str,
                 run_id: str, status: str = None, conclusion: str = None, created_items: list = None):
        # workflow_name is the run's directory (safe_path_name of the display name);
        # display_name is the raw run['name'], which is what trajectory.json carries.
        self.text_data:str = data
        self.repo_owner = repo_owner
        self.repo_name = repo_name
        self.display_name = display_name
        self.run_id = run_id
        run_dir = Path(paths.repo_dir(repo_owner, repo_name)) / "workflows" / workflow_name / run_id
        self.run_dir = run_dir
        self.artifacts_dir = run_dir / "artifacts"
        self.sources: list[str] = []  # set by extract_trajectory; empty when it extracts nothing
        self.out_path = str(run_dir / "trajectory" / "trajectory.json")
        self.status = status
        self.conclusion = conclusion
        # None means no `gh aw audit` was available: read the artifact instead.
        self.created_items = created_items
        os.makedirs(os.path.dirname(self.out_path), exist_ok=True)  # Ensure the directory exists

    ADAPTERS: list[type[Adapter]] = [ClaudeAdapter, GoogleAdapter, OpenAIAdapter]

    def _group_iterations(self, steps: list[Step]) -> dict:
        system_steps = []
        final_step = None
        iterations = []
        current = None
        owner_by_call_id: dict[str, dict] = {}

        def new_iteration():
            return {"thinking": [], "actions": [], "results": [], "_has_result": False}

        def flush():
            nonlocal current
            if current is not None:
                current["thinking"] = "\n\n".join(current["thinking"])
                del current["_has_result"]
                iterations.append(current)
            current = None

        for s in steps:
            if s.kind == "system":
                system_steps.append(s.to_dict())
            elif s.kind == "final":
                final_step = s.to_dict()
            elif s.kind == TURN_END:
                # The source knows where the model's reply ended even though no
                # result closed the round (Copilot built-in calls on the replies-only tier).
                flush()
            elif s.kind in ("thinking", "text", "action"):
                # A fresh result already landed on the open iteration, so this
                # request-side step belongs to the next round, not this one.
                if current is None or current["_has_result"]:
                    flush()
                    current = new_iteration()
                if s.kind in ("thinking", "text"):
                    current["thinking"].append(s.content)
                else:
                    current["actions"].append({"tool": s.tool, "content": s.content,
                                                "call_id": s.call_id})
                    if s.call_id is not None:
                        owner_by_call_id[s.call_id] = current
            elif s.kind == "result":
                # Route the result back to the iteration whose action it actually
                # answers (matched by call_id), since parallel tool calls can make
                # results stream back out of order relative to the open iteration.
                owner = owner_by_call_id.get(s.call_id) if s.call_id is not None else None
                if owner is None:
                    if current is None:
                        current = new_iteration()
                    owner = current
                owner["results"].append({"tool": s.tool, "content": s.content,
                                          "is_error": s.is_error, "call_id": s.call_id})
                if owner is current:
                    current["_has_result"] = True
        flush()

        return {"system": system_steps, "iterations": iterations, "final": final_step}

    @staticmethod
    def _to_single_or_list(items: list[dict]) -> Any:
        trimmed = [{k: v for k, v in item.items() if k != "call_id"} for item in items]
        if len(trimmed) == 0:
            return None
        if len(trimmed) == 1:
            return trimmed[0]
        return trimmed

    def _build_pipeline_trajectory(self, grouped: dict) -> list[dict]:
        """Reshape the grouped iterations into the {thought, action, result}
        format used across the trajectory-mining pipeline (see misc/DATA_PIPELINE.md)."""
        pipeline_steps = []
        for iteration in grouped["iterations"]:
            pipeline_steps.append({
                "thought": iteration["thinking"],
                "action": self._to_single_or_list(iteration["actions"]),
                "result": self._to_single_or_list(iteration["results"]),
            })
        return pipeline_steps

    def _read_agent_artifact(self, relative_path: str) -> str | None:
        return read_agent_artifact(self.artifacts_dir, self.run_id, relative_path)

    def _extract_copilot_steps(self) -> list[Step]:
        """Last resort for runs whose job log holds no model events at all.

        Copilot CLI never writes an event stream there, so every line sniffer
        misses and the run looks empty; its session only survives in the agent
        artifact. See `copilot_steps` and `misc/copilot_gaw.md`."""
        source, steps, results_source = copilot_steps(self.artifacts_dir, self.run_id)
        if not steps:
            logger.debug(f"No Copilot tool calls in the agent artifact for run {self.run_id}")
            return []
        self.sources = copilot_source_files(self.artifacts_dir, self.run_id, source, results_source)

        system = {"engine": "copilot", "source": source}
        if results_source:
            system["results_source"] = results_source
        usage = self._read_agent_artifact("agent_usage.json")
        if usage is not None:
            try:
                system["usage"] = json.loads(usage)
            except json.JSONDecodeError:
                logger.warning(f"Unreadable agent_usage.json for run {self.run_id}")
        steps.insert(0, Step("system", CopilotAdapter.name, content=system))

        actions = sum(1 for s in steps if s.kind == "action")
        results = sum(1 for s in steps if s.kind == "result")
        logger.info(f"Recovered {actions} action(s) and {results} result(s) from the "
                    f"Copilot {source} record for run {self.run_id}"
                    + (f", results as the {results_source} record has them" if results_source else ""))
        return steps

    def _load_safe_outputs(self) -> list:
        """Read the items this run created from its safe-outputs-items artifact."""
        matches = sorted(self.artifacts_dir.glob(f"artifact_{self.run_id}_safe-outputs-items_*.zip"))
        if not matches:
            logger.warning(f"No safe-outputs-items artifact found for run {self.run_id}")
            return []

        with zipfile.ZipFile(matches[0]) as zf:
            try:
                raw = zf.read("safe-output-items.jsonl").decode("utf-8")
            except KeyError:
                logger.warning(f"safe-output-items.jsonl missing from {matches[0]}")
                return []

        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    def copy_sources(self) -> None:
        """Copy the artifact files a Copilot trajectory was read from to the logs/ paths its
        `sources` names. Separate from `extract_trajectory` because the validator re-runs that
        one and must not write to the tree. After an extraction that found nothing it does
        nothing, since any trajectory.json already there still names the existing copies."""
        if self.sources:
            copy_copilot_sources(self.run_dir, self.run_id, self.sources)

    def extract_trajectory(self):
        
        provider = None
        
        steps: list[Step] = []
        for line in self.text_data.splitlines():
            data = None
            cleaned = TS_PREFIX.sub("", line, count=1).strip()
            try:
                data = json.loads(cleaned)
                if not isinstance(data, dict):
                    logger.warning(f"Line is not a JSON object: {cleaned}")
                    raise json.JSONDecodeError("Not an object", "", 0)
            except json.JSONDecodeError:
                continue  # Ignore lines that are not valid JSON
            if provider is None:
                logger.debug(f"Sniffing provider for data: {data} from line {line}")
                provider = next((a for a in self.ADAPTERS if a.sniff(data)), None)

            if provider is not None:
                logger.debug(f"Using provider {provider.name}" )
                new_steps = provider.parse(data)
                logger.debug(f"Parsed steps: {[s.content for s in new_steps]}")
                steps.extend(new_steps)
            else:
                logger.warning(f"Unknown provider for data: {data}")
        
        # The provider is latched per file, so the engine is a property of the
        # whole run, not of any one step.
        engine = provider.name if steps else CopilotAdapter.name
        # What the trajectory was read from, as paths relative to the run dir; the Copilot
        # fallback replaces it with the artifact files it used, at the logs/ paths
        # `copy_sources` copies them to.
        job_log = find_job_log(self.run_dir, self.run_id)
        self.sources = [job_log] if job_log else []
        if len(steps) == 0:
            steps = self._extract_copilot_steps()

        if len(steps) == 0:
            self.sources = []
            logger.warning(f"No steps extracted from data.")
        else:
            grouped = self._group_iterations(steps)

            iterations_payload = json.dumps(grouped, indent=2, ensure_ascii=False)
            iterations_path = Path(self.out_path).with_name("trajectory_iterations.json")
            iterations_path.write_text(iterations_payload, encoding="utf-8")
            if self.created_items is not None:
                output = self.created_items
            else:
                output = self._load_safe_outputs()

            # The repo is in the file because a run id alone can't be looked up:
            # the REST endpoint needs owner/repo, and the path is lost once the file is copied out.
            trajectory_json = {
                "repo_owner": self.repo_owner,
                "repo_name": self.repo_name,
                "workflow_name": self.display_name,
                "run_id": self.run_id,
                "engine": engine,
                "sources": self.sources,
                "status": self.status,
                "conclusion": self.conclusion,
                "output": output,
                "trajectory": self._build_pipeline_trajectory(grouped),
            }
            trajectory_payload = json.dumps(trajectory_json, indent=2, ensure_ascii=False)
            Path(self.out_path).write_text(trajectory_payload, encoding="utf-8")

