"""Log public agent actions and outputs; no hidden model reasoning or credentials."""

from agents import AgentHooks

from scripts.observability import event


class TerminalAgentHooks(AgentHooks):
    async def on_start(self, context, agent):
        event("agent.start", agent=agent.name)

    async def on_end(self, context, agent, output):
        event("agent.output", agent=agent.name, output=output)

    async def on_llm_start(self, context, agent, system_prompt, input_items):
        event("model.start", agent=agent.name)

    async def on_llm_end(self, context, agent, response):
        event("model.complete", agent=agent.name,
              input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens,
              tool_calls=[{"name": item.name, "arguments": item.arguments}
                          for item in response.output if getattr(item, "type", None) == "function_call"])

    async def on_tool_start(self, context, agent, tool):
        event("tool.start", agent=agent.name, tool=tool.name,
              arguments=getattr(context, "tool_arguments", None))

    async def on_tool_end(self, context, agent, tool, result):
        event("tool.complete", agent=agent.name, tool=tool.name, result=result)
