"""A harness that runs its loop in this process calls the interception server on loopback,
even when the runtime reaches the server at another URL."""

import contextlib

import httpx
import pytest

import verifiers.v1 as vf
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.interception.tunnel.base import Tunnel
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend
from verifiers.v1.runtimes.egress import EgressProxy, NetworkPolicy


class InProcessHarness(vf.Harness):
    RUNS_IN_PROCESS = True
    NEEDS_CONTAINER = False
    SUPPORTS_TOOL_INTERCEPTION = True

    async def launch(
        self,
        ctx,
        trace,
        runtime,
        endpoint,
        secret,
        mcp_urls,
        data,
        tool_interception_url=None,
    ):
        trace.info["urls"] = [endpoint, tool_interception_url]
        async with httpx.AsyncClient(trust_env=False) as client:
            await client.post(
                f"{endpoint}/chat/completions",
                headers={"Authorization": f"Bearer {secret}"},
                json={
                    "model": ctx.model,
                    "messages": [{"role": "user", "content": data.prompt}],
                },
            )
        return ProgramResult(exit_code=0, stdout="", stderr="")


class RefusingTask(vf.Task):
    """Refuses the first model call, so a call that arrives needs no model behind it. The
    hook also makes the rollout hand out its tool gate."""

    @vf.stop
    async def call_arrived(self, request: vf.Request) -> bool:
        return True


class UnreachableTunnel(Tunnel):
    @contextlib.asynccontextmanager
    async def expose(self, port):
        yield "http://tunnel.invalid"


@pytest.mark.parametrize("route", ["docker proxy", "tunnel"])
async def test_in_process_harness_reaches_the_interception_server(monkeypatch, route):
    server = InterceptionServer()
    if route == "tunnel":
        server.tunnel = UnreachableTunnel()
    else:
        # The rewrite Docker applies, with no proxy listening behind it.
        proxy = EgressProxy(NetworkPolicy(vf.NetworkPolicyConfig(allow=[]), []))
        monkeypatch.setattr(
            SubprocessBackend,
            "host_url",
            lambda self, url: proxy.callback_url(url, "127.0.0.1"),
        )
    config = vf.AgentConfig(model="unused", runtime=vf.SubprocessConfig())
    async with server, vf.Agent(config, interception=server) as agent:
        agent.harness = InProcessHarness(vf.HarnessConfig())
        trace = await agent.run(RefusingTask(vf.TaskData(prompt="Do nothing")))

    assert trace.ok, trace.errors
    assert trace.stop_condition == "call_arrived"
    loopback = f"http://127.0.0.1:{server.port}"
    assert trace.info["urls"] == [f"{loopback}/v1", f"{loopback}/tool"]
