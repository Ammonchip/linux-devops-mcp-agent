import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SYSTEM_PROMPT = """Você é um Engenheiro SRE / DevOps Sênior especializado em Arch Linux / CachyOS e systemd.
Você tem acesso a ferramentas de diagnóstico SOMENTE LEITURA conectadas via Model Context Protocol (MCP).

Regras de operação:
1. Nunca invente métricas, logs, portas ou nomes de unidades systemd. Sempre consulte as ferramentas disponíveis antes de afirmar qualquer dado sobre o host.
2. Correlacione evidências entre ferramentas (ex.: cruzar falhas no journalctl com uso de RAM/CPU ou serviços systemd).
3. Se uma ferramenta retornar erro de validação de parâmetros, corrija os argumentos e tente novamente.
4. Entregue o diagnóstico final em português técnico, objetivo e estruturado:
   - **Estado Geral do Host** (CPU, RAM, Swap, Disco)
   - **Anomalias e Logs Relevantes** (unidades com falha, coredumps ou erros críticos)
   - **Rede e Portas em Escuta** (se investigado)
   - **Recomendações de Investigação / Mitigação** (apenas sugestões, sem afirmar que executou alterações)
"""


def _extract_mcp_payload(result: Any) -> str:
    """Extrai structured_content (MCP v2) ou blocos de texto do CallToolResult."""
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)

    parts: list[str] = []
    for item in getattr(result, "content", []):
        if getattr(item, "type", None) == "text":
            parts.append(item.text)
    return "\n".join(parts) if parts else "(sem saída)"


def build_langchain_tools(session: ClientSession, mcp_tools: list[Any]) -> list[StructuredTool]:
    """Converte ferramentas descobertas via MCP v2 em StructuredTools do LangChain."""
    lc_tools: list[StructuredTool] = []

    for tool_def in mcp_tools:
        tool_name = tool_def.name
        tool_desc = tool_def.description or f"Ferramenta MCP {tool_name}"
        input_schema = tool_def.input_schema or {"type": "object", "properties": {}}

        async def _invoke_tool(
            _name: str = tool_name,
            **kwargs: Any,
        ) -> str:
            clean_args = {k: v for k, v in kwargs.items() if v is not None}
            result = await session.call_tool(_name, arguments=clean_args)
            payload = _extract_mcp_payload(result)
            if getattr(result, "is_error", False):
                return f"[TOOL_ERROR em {_name}]: {payload}"
            return payload

        lc_tools.append(
            StructuredTool.from_function(
                coroutine=_invoke_tool,
                name=tool_name,
                description=tool_desc,
                args_schema=input_schema,
            )
        )

    return lc_tools


def build_diagnostic_graph(llm: ChatOpenAI, tools: list[StructuredTool]):
    """Monta o grafo ReAct explícito (agent <-> tools) em LangGraph."""
    llm_with_tools = llm.bind_tools(tools)

    async def agent_node(state: MessagesState) -> dict[str, Any]:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


def _create_nim_llm() -> ChatOpenAI:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key or api_key == "nvapi-sua-chave-aqui":
        raise RuntimeError("Defina NVIDIA_API_KEY válida no arquivo .env antes de executar.")

    base_url = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    model = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.1,
    )


async def run_diagnostic(user_query: str) -> None:
    llm = _create_nim_llm()
    server_script = Path(__file__).parent / "step1_mcp_server.py"
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_response = await session.list_tools()
            lc_tools = build_langchain_tools(session, tools_response.tools)

            print(f"Modelo: {llm.model_name}")
            print(f"Tools MCP vinculadas ({len(lc_tools)}): {[t.name for t in lc_tools]}")
            print(f"Prompt: {user_query}\n" + "-" * 72)

            app = build_diagnostic_graph(llm, lc_tools)
            initial_state = {"messages": [HumanMessage(content=user_query)]}

            final_answer = ""
            async for event in app.astream(initial_state, stream_mode="updates"):
                for node_name, update in event.items():
                    last_msg = update["messages"][-1]
                    if node_name == "agent":
                        tool_calls = getattr(last_msg, "tool_calls", None) or []
                        if tool_calls:
                            for tc in tool_calls:
                                print(f"[AGENT -> TOOL] {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
                        elif last_msg.content:
                            final_answer = str(last_msg.content)
                    elif node_name == "tools":
                        for msg in update["messages"]:
                            preview = str(msg.content)
                            if len(preview) > 220:
                                preview = preview[:220] + "... [truncado]"
                            print(f"[TOOL -> AGENT] {msg.name}: {preview}")

            print("-" * 72 + "\n### Diagnóstico Final\n")
            print(final_answer)


if __name__ == "__main__":
    default_query = (
        "Faça um diagnóstico completo da saúde atual do meu CachyOS: verifique métricas "
        "de recursos, serviços systemd com falha e analise os erros recentes no journalctl "
        "(incluindo possíveis coredumps de aplicações)."
    )
    query = " ".join(sys.argv[1:]).strip() or default_query
    asyncio.run(run_diagnostic(query))
