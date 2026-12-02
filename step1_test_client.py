import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _print_tool_result(tool_name: str, result) -> None:
    is_error = getattr(result, "is_error", False)
    print(f"\n=== RESULTADO: {tool_name} (is_error={is_error}) ===")

    structured = getattr(result, "structured_content", None)
    if structured is not None and not is_error:
        print(json.dumps(structured, indent=2, ensure_ascii=False))
        return

    for item in result.content:
        if getattr(item, "type", None) == "text":
            try:
                parsed = json.loads(item.text)
                print(json.dumps(parsed, indent=2, ensure_ascii=False))
            except json.JSONDecodeError:
                print(item.text)


async def main() -> None:
    server_script = Path(__file__).parent / "step1_mcp_server.py"
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_result = await session.initialize()
            print(
                f"Conectado ao servidor: {init_result.server_info.name} "
                f"(versao {init_result.server_info.version})"
            )

            tools_response = await session.list_tools()
            print(f"\nFerramentas descobertas ({len(tools_response.tools)}):")
            for tool in tools_response.tools:
                schema = tool.input_schema or {}
                props = list(schema.get("properties", {}).keys())
                print(f"  - {tool.name}({', '.join(props)}): {tool.description}")

            # 1. Metricas do sistema
            res_metrics = await session.call_tool("get_system_metrics", arguments={})
            _print_tool_result("get_system_metrics", res_metrics)

            # 2. Servicos systemd com falha
            res_failed = await session.call_tool("get_failed_services", arguments={})
            _print_tool_result("get_failed_services", res_failed)

            # 3. Logs recentes de erro do journalctl
            res_logs = await session.call_tool(
                "get_journal_logs",
                arguments={"priority": "err", "lines": 10},
            )
            _print_tool_result("get_journal_logs", res_logs)

            # 4. Portas em escuta
            res_ports = await session.call_tool(
                "get_listening_ports",
                arguments={"protocol": "tcp"},
            )
            _print_tool_result("get_listening_ports", res_ports)

            # 5. Teste negativo de sanitizacao (deve retornar is_error=True sem quebrar sessao)
            res_invalid = await session.call_tool(
                "get_journal_logs",
                arguments={"unit": "sshd.service; rm -rf /", "lines": 5},
            )
            _print_tool_result("get_journal_logs [sanitization_check]", res_invalid)


if __name__ == "__main__":
    asyncio.run(main())
