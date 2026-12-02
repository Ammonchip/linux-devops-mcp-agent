import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MUTABLE_TOOLS = {
    "restart_user_service",
    "restart_system_service",
    "vacuum_system_journal",
}

RISK_METADATA: dict[str, dict[str, str]] = {
    "restart_user_service": {
        "risk_level": "MEDIO",
        "impact": "Reinicia um daemon da sessao grafica/audio do usuario atual.",
    },
    "restart_system_service": {
        "risk_level": "ALTO",
        "impact": "Reinicia um servico global do sistema operacional via sudo -n.",
    },
    "vacuum_system_journal": {
        "risk_level": "MEDIO",
        "impact": "Remove arquivos arquivados antigos do systemd journal acima do limite.",
    },
}

SYSTEM_PROMPT = """Você é um Engenheiro SRE / DevOps Sênior especializado em Arch Linux / CachyOS e systemd.
Você está conectado a um servidor MCP com ferramentas READ-ONLY e ferramentas MUTÁVEIS.

Regras de operação:
1. Sempre diagnostique o estado atual com ferramentas READ-ONLY antes de executar qualquer ação mutável.
2. NUNCA peça confirmação em texto livre antes de chamar uma ferramenta mutável. Quando o usuário solicitar uma ação mutável (como reiniciar um serviço ou limpar o journal), invoque a ferramenta diretamente — mesmo que os logs estejam limpos — pois o grafo interceptará a chamada automaticamente via gate determinístico Human-in-the-Loop (`interrupt`).
3. Se o operador humano REJEITAR a ação no gate HITL, respeite imediatamente a decisão, NÃO tente executar a mesma ação novamente e apresente alternativas manuais seguras.
4. Após uma ação mutável ser aprovada e executada, analise o campo `post_check_status` e confirme o resultado técnico ao usuário.
"""


def _extract_mcp_payload(result: Any) -> str:
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)

    parts: list[str] = []
    for item in getattr(result, "content", []):
        if getattr(item, "type", None) == "text":
            parts.append(item.text)
    return "\n".join(parts) if parts else "(sem saída)"


def build_langchain_tools(session: ClientSession, mcp_tools: list[Any]) -> list[StructuredTool]:
    lc_tools: list[StructuredTool] = []

    for tool_def in mcp_tools:
        tool_name = tool_def.name
        tool_desc = tool_def.description or f"Ferramenta MCP {tool_name}"
        input_schema = tool_def.input_schema or {"type": "object", "properties": {}}

        async def _invoke_tool(_name: str = tool_name, **kwargs: Any) -> str:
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


def build_hitl_graph(
    llm: ChatOpenAI,
    tools: list[StructuredTool],
    checkpointer: AsyncSqliteSaver,
):
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    async def agent_node(state: MessagesState) -> dict[str, Any]:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    def route_after_agent(state: MessagesState) -> Literal["human_approval", "tools", "__end__"]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if not tool_calls:
            return END

        has_mutable = any(tc["name"] in MUTABLE_TOOLS for tc in tool_calls)
        if has_mutable:
            return "human_approval"
        return "tools"

    def human_approval_node(state: MessagesState) -> Command[Literal["tools", "agent"]]:
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return Command(goto="agent")

        pending_actions = []
        for tc in last_msg.tool_calls:
            if tc["name"] in MUTABLE_TOOLS:
                meta = RISK_METADATA.get(
                    tc["name"],
                    {"risk_level": "ALTO", "impact": "Modifica estado do sistema."},
                )
                pending_actions.append(
                    {
                        "tool_call_id": tc["id"],
                        "tool": tc["name"],
                        "args": tc["args"],
                        "risk_level": meta["risk_level"],
                        "impact": meta["impact"],
                    }
                )

        decision = interrupt(
            {
                "type": "mutable_action_approval",
                "actions": pending_actions,
            }
        )

        approved = bool(isinstance(decision, dict) and decision.get("approved") is True)
        if approved:
            return Command(goto="tools")

        reason = ""
        if isinstance(decision, dict) and decision.get("reason"):
            reason = f" Motivo informado: {decision['reason']}"

        rejection_messages: list[ToolMessage] = []
        for tc in last_msg.tool_calls:
            if tc["name"] in MUTABLE_TOOLS:
                msg_text = (
                    f"[AÇÃO REJEITADA PELO OPERADOR HUMANO] A execução de '{tc['name']}' "
                    f"com argumentos {json.dumps(tc['args'], ensure_ascii=False)} foi negada.{reason}"
                )
            else:
                msg_text = (
                    f"[EXECUÇÃO ADIADA] '{tc['name']}' estava no mesmo lote de uma ação mutável "
                    "rejeitada pelo operador. Chame-a isoladamente se ainda precisar."
                )
            rejection_messages.append(
                ToolMessage(
                    tool_call_id=tc["id"],
                    name=tc["name"],
                    content=msg_text,
                )
            )

        return Command(goto="agent", update={"messages": rejection_messages})

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("human_approval", human_approval_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "human_approval": "human_approval",
            "tools": "tools",
            END: END,
        },
    )
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=checkpointer)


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


def _prompt_operator_decision(interrupt_payload: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("[HUMAN-IN-THE-LOOP] APROVAÇÃO NECESSÁRIA ANTES DE ALTERAR O SISTEMA")
    print("=" * 72)
    for idx, act in enumerate(interrupt_payload.get("actions", []), start=1):
        print(f"  Ação #{idx}: {act['tool']}")
        print(f"  Argumentos: {json.dumps(act['args'], ensure_ascii=False)}")
        print(f"  Nível de Risco: {act['risk_level']}")
        print(f"  Impacto: {act['impact']}")
        print("-" * 72)

    raw = input("Aprovar execução? [s/N] (ou digite o motivo da recusa): ").strip()
    if raw.lower() in {"s", "sim", "y", "yes"}:
        print("[HITL] Operador APROVOU a execução.\n")
        return {"approved": True}

    reason = raw if raw.lower() not in {"", "n", "nao", "não", "no"} else "Negado pelo operador."
    print(f"[HITL] Operador REJEITOU a execução ({reason}).\n")
    return {"approved": False, "reason": reason}


async def run_hitl_session(
    user_query: str | None,
    thread_id: str,
    db_path: str,
    inspect_only: bool = False,
) -> None:
    llm = _create_nim_llm()
    server_script = Path(__file__).parent / "step3_mcp_server.py"
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
        env=os.environ.copy(),
    )

    config = {"configurable": {"thread_id": thread_id}}

    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_response = await session.list_tools()
                lc_tools = build_langchain_tools(session, tools_response.tools)
                app = build_hitl_graph(llm, lc_tools, checkpointer)

                if inspect_only:
                    snapshot = await app.aget_state(config)
                    msgs = snapshot.values.get("messages", [])
                    print(f"Thread ID: {thread_id} | DB: {db_path}")
                    print(f"Mensagens persistidas no checkpoint: {len(msgs)}")
                    print(f"Próximos nós pendentes: {snapshot.next}")
                    return

                print(f"Modelo: {llm.model_name}")
                print(f"Thread ID (SQLite): {thread_id} -> {db_path}")
                print(f"Tools MCP ({len(lc_tools)}): {[t.name for t in lc_tools]}")

                next_input: Any = None
                if user_query:
                    print(f"Prompt: {user_query}\n" + "-" * 72)
                    next_input = {"messages": [HumanMessage(content=user_query)]}
                else:
                    print("Retomando thread existente do SQLite...\n" + "-" * 72)

                final_answer = ""
                while True:
                    interrupted_payload: dict[str, Any] | None = None

                    async for event in app.astream(
                        next_input,
                        config=config,
                        stream_mode="updates",
                    ):
                        if "__interrupt__" in event:
                            interrupt_tuple = event["__interrupt__"]
                            if interrupt_tuple:
                                interrupted_payload = interrupt_tuple[0].value
                            continue

                        for node_name, update in event.items():
                            if not isinstance(update, dict) or "messages" not in update:
                                continue
                            last_msg = update["messages"][-1]
                            if node_name == "agent":
                                tool_calls = getattr(last_msg, "tool_calls", None) or []
                                if tool_calls:
                                    for tc in tool_calls:
                                        tag = "MUTABLE" if tc["name"] in MUTABLE_TOOLS else "READ"
                                        print(
                                            f"[AGENT -> {tag}] {tc['name']}"
                                            f"({json.dumps(tc['args'], ensure_ascii=False)})"
                                        )
                                elif last_msg.content:
                                    final_answer = str(last_msg.content)
                            elif node_name == "tools":
                                for msg in update["messages"]:
                                    preview = str(msg.content)
                                    if len(preview) > 220:
                                        preview = preview[:220] + "... [truncado]"
                                    print(f"[TOOL -> AGENT] {msg.name}: {preview}")

                    if interrupted_payload is not None:
                        decision = _prompt_operator_decision(interrupted_payload)
                        next_input = Command(resume=decision)
                        continue

                    break

                print("-" * 72 + "\n### Resposta Final do Copiloto\n")
                print(final_answer)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copiloto DevOps Linux com MCP, LangGraph HITL e SQLite."
    )
    parser.add_argument(
        "--thread-id",
        default="cachyos-ops-01",
        help="Identificador da sessao persistida no SQLite.",
    )
    parser.add_argument(
        "--db-path",
        default="devops_checkpoints.sqlite",
        help="Caminho do banco SQLite de checkpoints.",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspeciona o estado persistido no SQLite para o thread-id informado.",
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Instrucao para o agente.",
    )
    args = parser.parse_args()
    query_str = " ".join(args.query).strip() or None

    if not args.inspect and not query_str:
        query_str = (
            "Verifique os logs recentes do wireplumber.service ou pipewire.service e, "
            "para estabilizar a pilha de áudio da sessão, reinicie o serviço wireplumber.service."
        )

    asyncio.run(
        run_hitl_session(
            user_query=query_str,
            thread_id=args.thread_id,
            db_path=args.db_path,
            inspect_only=args.inspect,
        )
    )


if __name__ == "__main__":
    main()
