"""`Task.cleanup` frees what `setup` made on the host, however the trace ends, and not
before the rollout is done with it."""

import asyncio
import contextlib
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import ClassVar

import pytest

import verifiers.v1 as vf
from verifiers.v1 import grading
from verifiers.v1.cli.debug import debug_task
from verifiers.v1.cli.validate import _run_check
from verifiers.v1.configs.cli.debug import DebugConfig
from verifiers.v1.configs.cli.validate import ValidateConfig
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend
from verifiers.v1.runtimes.deployment import Deployment
from verifiers.v1.task import cleanup_task


class ScratchState(vf.State):
    directory: str = ""


class ScratchTask(vf.Task[vf.TaskData, ScratchState]):
    """`setup` makes one host directory per trace and keeps its path on the task."""

    failures: ClassVar[Counter] = Counter()
    """How many more times each hook raises. Shared with the copies that grading makes."""

    def __init__(self, root: Path, **data) -> None:
        super().__init__(vf.TaskData(prompt="Do nothing", **data))
        self.root = root
        self.directories: dict[str, Path] = {}

    def fail(self, hook: str) -> None:
        if self.failures[hook]:
            self.failures[hook] -= 1
            raise RuntimeError(f"{hook} failed")

    def directory(self, trace: vf.Trace) -> Path:
        return self.directories[trace.id]

    async def setup(self, trace: vf.Trace) -> None:
        self.directories[trace.id] = Path(tempfile.mkdtemp(dir=self.root))
        self.fail("setup")

    async def finalize(self, trace: vf.Trace) -> None:
        (self.directory(trace) / "patch").touch()
        trace.info["solver_directory"] = str(self.directory(trace))

    @vf.reward
    async def solver_directory_is_kept(self, trace: vf.Trace) -> float:
        self.fail("scoring")
        return float((Path(trace.info["solver_directory"]) / "patch").exists())

    async def cleanup(self, trace: vf.Trace) -> None:
        shutil.rmtree(self.directory(trace), ignore_errors=True)
        self.fail("cleanup")


class TraceIdTask(ScratchTask):
    """Derives the path from `trace.id`, so a grading copy uses the same directory."""

    def directory(self, trace):
        return self.root / trace.id

    async def setup(self, trace):
        self.directory(trace).mkdir(exist_ok=True)


class StateTask(ScratchTask):
    """Keeps the path on `trace.state`, which isolated grading replaces."""

    def directory(self, trace):
        return Path(trace.state.directory)

    async def setup(self, trace):
        trace.state.directory = tempfile.mkdtemp(dir=self.root)


class StubHarness(vf.Harness):
    NEEDS_CONTAINER = False
    SUPPORTS_RESUME = True

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        return ProgramResult(exit_code=0, stdout="", stderr="")


class HangingHarness(StubHarness):
    launched: asyncio.Event

    async def launch(self, *args, **kwargs):
        self.launched.set()
        await asyncio.Event().wait()


def make_agent(harness_cls=StubHarness) -> vf.Agent:
    agent = vf.Agent(vf.AgentConfig(model="unused", runtime=vf.SubprocessConfig()))
    agent.harness = harness_cls(vf.HarnessConfig())
    return agent


@pytest.fixture
def isolated_grading(monkeypatch):
    """Let the subprocess runtime grade in a runtime of its own, as a container does. The
    tasks here declare no artifacts, so nothing is restored onto the host."""

    async def restore(runtime, artifacts) -> None:
        assert not any(artifacts.values())

    monkeypatch.setattr(grading, "restore", restore)
    monkeypatch.setattr(SubprocessBackend, "SUPPORTS_TASK_IMAGES", True)
    monkeypatch.setattr(grading, "backoff", lambda attempt: 0.0)


@pytest.mark.parametrize(
    ("failures", "ok"),
    [
        ({}, True),
        ({"setup": 2}, False),
        ({"scoring": 2}, False),
        ({"cleanup": 2}, True),
    ],
    ids=["no failure", "setup fails", "scoring fails", "cleanup fails"],
)
async def test_agent_run_frees_each_trace(tmp_path, monkeypatch, failures, ok):
    monkeypatch.setattr(ScratchTask, "failures", Counter(failures))
    task = ScratchTask(tmp_path)
    async with make_agent() as agent:
        traces = await asyncio.gather(agent.run(task), agent.run(task))
    assert [trace.ok for trace in traces] == [ok, ok]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "failures",
    [{}, {"scoring": 1}, {"verifier start": 1}],
    ids=["no failure", "scoring fails once", "verifier fails to start once"],
)
@pytest.mark.parametrize("task_cls", [ScratchTask, TraceIdTask, StateTask])
async def test_isolated_grading_keeps_the_solver_state(
    tmp_path, monkeypatch, isolated_grading, task_cls, failures
):
    """A grading retry still finds the solver's directory, and nothing is left after it."""
    monkeypatch.setattr(ScratchTask, "failures", Counter(failures))
    task = task_cls(tmp_path, scoring=vf.ScoringConfig(mode="isolated"))
    start_verifier = Deployment.verifier

    @contextlib.asynccontextmanager
    async def verifier(deployment, config, env):
        task.fail("verifier start")
        async with start_verifier(deployment, config, env) as runtime:
            yield runtime

    monkeypatch.setattr(Deployment, "verifier", verifier)
    async with make_agent() as agent:
        trace = await agent.run(task)
    assert trace.ok, trace.errors
    assert not ScratchTask.failures.total()
    assert trace.reward == 1.0
    assert not list(tmp_path.iterdir())


async def grade_in_a_new_box(task, trace, runtime) -> None:
    scoring = vf.ScoringConfig(mode="isolated")
    await vf.grade_submission(task, trace, runtime, scoring=scoring)


async def test_grading_from_finalize_keeps_the_solver_state(tmp_path, isolated_grading):
    """The rollout still scores after its own `finalize` graded the submission."""

    class GradingTask(TraceIdTask):
        async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
            await super().finalize(trace)
            await grade_in_a_new_box(self, trace, runtime)

    async with make_agent() as agent:
        trace = await agent.run(GradingTask(tmp_path))
    assert trace.ok, trace.errors
    assert trace.reward == 1.0
    assert not list(tmp_path.iterdir())


async def test_grading_twice_in_a_closed_interaction_keeps_the_solver_state(
    tmp_path, isolated_grading
):
    """The trace is complete once closed, but its cleanup runs when the block ends."""
    task = StateTask(tmp_path)
    async with make_agent() as agent, agent.provision(task) as runtime:
        async with agent.interaction(task, runtime=runtime) as interaction:
            await interaction.close()
            for _ in range(2):
                await grade_in_a_new_box(task, interaction.trace, runtime)
                assert interaction.trace.reward == 1.0
    assert not list(tmp_path.iterdir())


async def interact(task):
    async with make_agent() as agent, agent.interaction(task):
        assert list(task.root.iterdir())


async def cancel(task):
    async with make_agent(HangingHarness) as agent:
        agent.harness.launched = asyncio.Event()
        run = asyncio.create_task(agent.run(task))
        async with asyncio.timeout(30):
            await agent.harness.launched.wait()
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run


async def grade_a_finished_trace(task):
    async with make_agent() as agent, agent.provision(task) as runtime:
        trace = await agent.run(task, runtime=runtime)
        await grade_in_a_new_box(task, trace, runtime)


async def validate(task):
    config = ValidateConfig(runtime=vf.SubprocessConfig())
    row = await _run_check(task, config, "noop")
    assert row["reward"] == 1.0


async def debug(task):
    config = DebugConfig(runtime=vf.SubprocessConfig(), command="true")
    trace, _ = await debug_task(task, config)
    assert trace.ok


@pytest.mark.parametrize(
    "run_setup", [interact, cancel, grade_a_finished_trace, validate, debug]
)
async def test_every_caller_of_setup_cleans_up(tmp_path, isolated_grading, run_setup):
    await run_setup(ScratchTask(tmp_path))
    assert not list(tmp_path.iterdir())


async def test_validate_cleans_up_when_cancelled_in_teardown(tmp_path, monkeypatch):
    async def close(deployment):
        raise asyncio.CancelledError

    monkeypatch.setattr(Deployment, "close", close)
    config = ValidateConfig(runtime=vf.SubprocessConfig())
    with pytest.raises(asyncio.CancelledError):
        await _run_check(ScratchTask(tmp_path), config, "setup")
    assert not list(tmp_path.iterdir())


async def test_cancelling_the_caller_does_not_interrupt_cleanup():
    started, finish = asyncio.Event(), asyncio.Event()
    finished = []

    class SlowTask(vf.Task):
        async def cleanup(self) -> None:
            started.set()
            await finish.wait()
            finished.append(True)

    task = SlowTask(vf.TaskData(prompt="Do nothing"))
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()), task=vf.TraceTask.from_task(task)
    )
    cleaning = asyncio.create_task(cleanup_task(task, trace))
    async with asyncio.timeout(30):
        await started.wait()
    cleaning.cancel()
    await asyncio.sleep(0)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await cleaning
    assert finished
