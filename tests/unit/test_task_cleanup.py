"""`Task.cleanup` frees what `setup` made on the host, however the trace ends."""

import asyncio
import contextlib
import shutil
import tempfile
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.cli.debug import debug_task
from verifiers.v1.cli.validate import _run_check
from verifiers.v1.configs.cli.debug import DebugConfig
from verifiers.v1.configs.cli.validate import ValidateConfig
from verifiers.v1.grading import grade_task
from verifiers.v1.runtimes import ProgramResult, provision_backend


class ScratchTask(vf.Task):
    """`setup` makes one host directory per trace. `fail` names the hooks that raise."""

    def __init__(self, root, fail=()):
        super().__init__(vf.TaskData(prompt="Do nothing"))
        self.root = root
        self.fail = fail
        self.scratch: dict[str, str] = {}

    async def setup(self, trace: vf.Trace) -> None:
        self.scratch[trace.id] = tempfile.mkdtemp(dir=self.root)
        if "setup" in self.fail:
            raise RuntimeError("setup failed")

    async def cleanup(self, trace: vf.Trace) -> None:
        shutil.rmtree(self.scratch.pop(trace.id))
        if "cleanup" in self.fail:
            raise RuntimeError("cleanup failed")

    @vf.reward
    async def scored(self) -> float:
        if "scoring" in self.fail:
            raise RuntimeError("scoring failed")
        return 1.0


class StubHarness(vf.Harness):
    NEEDS_CONTAINER = False
    SUPPORTS_RESUME = True

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        return ProgramResult(exit_code=0, stdout="", stderr="")


class HangingHarness(StubHarness):
    async def launch(self, *args, **kwargs):
        await asyncio.Event().wait()


def make_agent(harness_cls=StubHarness) -> vf.Agent:
    agent = vf.Agent(vf.AgentConfig(model="unused", runtime=vf.SubprocessConfig()))
    agent.harness = harness_cls(vf.HarnessConfig())
    return agent


async def interact(task):
    async with make_agent() as agent, agent.interaction(task):
        assert list(task.root.iterdir())


async def cancel(task):
    async with make_agent(HangingHarness) as agent:
        run = asyncio.create_task(agent.run(task))
        while not list(task.root.iterdir()):
            await asyncio.sleep(0.01)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run


async def grade_in_a_box_of_its_own(task):
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()), task=vf.TraceTask.from_task(task)
    )

    @contextlib.asynccontextmanager
    async def verifier(config, env):
        async with provision_backend(config, env=env) as backend:
            yield backend.bind()

    await grade_task(
        task,
        trace,
        vf.SubprocessConfig(),
        task.data.timeout,
        vf.ScoringConfig(),
        SimpleNamespace(prepare_verifier=lambda: asyncio.sleep(0), verifier=verifier),
    )
    assert trace.reward == 1.0


async def validate(task):
    config = ValidateConfig(runtime=vf.SubprocessConfig())
    row = await _run_check(task, config, "noop")
    assert row["reward"] == 1.0


async def debug(task):
    config = DebugConfig(runtime=vf.SubprocessConfig(), command="true")
    trace, _ = await debug_task(task, config)
    assert trace.ok


@pytest.mark.parametrize(
    ("fail", "ok"),
    [((), True), (("setup",), False), (("scoring",), False), (("cleanup",), True)],
)
async def test_agent_run_frees_each_trace(tmp_path, fail, ok):
    task = ScratchTask(tmp_path, fail)
    async with make_agent() as agent:
        traces = await asyncio.gather(agent.run(task), agent.run(task))
    assert [trace.ok for trace in traces] == [ok, ok]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "run_setup", [interact, cancel, grade_in_a_box_of_its_own, validate, debug]
)
async def test_every_caller_of_setup_cleans_up(tmp_path, run_setup):
    await run_setup(ScratchTask(tmp_path))
    assert not list(tmp_path.iterdir())
