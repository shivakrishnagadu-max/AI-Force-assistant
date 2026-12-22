"""AutoGen (autogen-agentchat >= 0.4) version of the support team.

Requires: pip install "autogen-agentchat>=0.4" "autogen-ext[openai]>=0.4"
and LLM_MODE=azure credentials. The specialists are exposed as tools so
retrieval stays security-trimmed and grounded no matter which agent the
selector picks; the LLM only decides *who* answers and phrases the reply.

NOTE: this path needs Azure OpenAI credentials and is not exercised by the
offline test suite.
"""
from __future__ import annotations

import asyncio

from ..auth import Principal
from ..config import settings
from .specialists import AgentResult

PLANNER_PROMPT = """You coordinate Tier-1 customer support for industrial equipment.
Pick the best specialist: document_agent (manuals/FAQ), video_agent (how-to videos),
web_agent (service status, bulletins). When a specialist has answered with
citations, reply with its answer verbatim and then the word TERMINATE.
If no specialist can answer, reply ESCALATE then TERMINATE."""


class AutoGenSupportTeam:
    def __init__(self, specialists: dict) -> None:
        from autogen_ext.models.openai import AzureOpenAIChatCompletionClient

        self.specialists = specialists
        self.client = AzureOpenAIChatCompletionClient(
            azure_deployment=settings.chat_deployment,
            model=settings.chat_deployment,
            api_version=settings.azure_openai_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
        )

    def _build_team(self, principal: Principal, results: dict[str, AgentResult]):
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
        from autogen_agentchat.teams import SelectorGroupChat

        agents = [AssistantAgent("planner", model_client=self.client, system_message=PLANNER_PROMPT)]
        for name, spec in self.specialists.items():

            def make_tool(spec=spec, name=name):
                def search(question: str) -> str:
                    """Answer the customer's question from this specialist's sources."""
                    r = spec.run(question, principal)
                    results[name] = r
                    return r.answer

                search.__name__ = f"{name}_search"
                return search

            agents.append(
                AssistantAgent(
                    name,
                    model_client=self.client,
                    tools=[make_tool()],
                    description=spec.description,
                    system_message=f"{spec.description} Always call your tool and return its answer unchanged.",
                    reflect_on_tool_use=False,
                )
            )
        stop = TextMentionTermination("TERMINATE") | MaxMessageTermination(8)
        return SelectorGroupChat(agents, model_client=self.client, termination_condition=stop)

    def run(self, question: str, principal: Principal) -> dict:
        results: dict[str, AgentResult] = {}
        team = self._build_team(principal, results)
        outcome = asyncio.run(team.run(task=question))
        trace = [{"step": "autogen", "speaker": m.source, "type": type(m).__name__} for m in outcome.messages]
        best = max(results.values(), key=lambda r: r.confidence, default=None)
        return {"result": best, "trace": trace}
