# Linux DevOps & Diagnostics Copilot (MCP + LangGraph HITL)

Agente autônomo de diagnóstico operacional e remediação controlada para **Linux (`systemd` / CachyOS / Arch)** construído sobre o **Model Context Protocol (MCP SDK v2)**, **LangGraph** com **Human-in-the-Loop (`interrupt` / `Command`)**, contratos estruturados em **Pydantic v2** e persistência de checkpoints em **SQLite (`AsyncSqliteSaver`)**.

---

## Arquitetura do Sistema

```mermaid
flowchart TD
    User([Operador SRE / CLI]) -->|Prompt| Graph[LangGraph StateGraph]
    Graph --> Agent[Node: agent<br/>LLM OpenAI-Compatible / NVIDIA NIM]
    Agent -->|tool_calls| Router{Roteador Condicional<br/>MUTABLE_TOOLS?}
    Agent -->|resposta final| User

    Router -->|Somente Read-Only| Tools[Node: tools<br/>ToolNode Async]
    Router -->|Contém Ação Mutável| HITL[Node: human_approval<br/>interrupt + SQLite Checkpoint]

    HITL -->|Aprovado: Command resume=True| Tools
    HITL -->|Rejeitado: ToolMessage pareada| Agent

    Tools <-->|JSON-RPC 2.0 over stdio| MCP[Servidor MCP v2<br/>step3_mcp_server.py]
    MCP --> ReadOnly[Read-Only Tools<br/>psutil · systemctl · journalctl · ss]
    MCP --> Mutable[Mutable Tools + Allowlist<br/>systemctl --user · sudo -n · vacuum]
    Graph <--> DB[(AsyncSqliteSaver<br/>devops_checkpoints.sqlite)]
```

---

## Decisões de Engenharia e Segurança

1. **Isolamento de Processo via MCP (`stdio`):** O servidor de ferramentas executa como subprocesso isolado comunicando-se via JSON-RPC 2.0 sobre `stdin`/`stdout`, com logs operacionais redirecionados exclusivamente para `stderr`.
2. **Contratos Tipados com Pydantic v2 (`structuredContent`):** Todas as ferramentas retornam modelos `BaseModel` explícitos, garantindo esquemas JSON determinísticos tanto no `input_schema` quanto no payload estruturado retornado ao agente.
3. **Defesa em Profundidade para Ações Mutáveis:**
   - **Camada 1 (Orquestração):** Qualquer chamada a ferramentas mutáveis (`restart_user_service`, `restart_system_service`, `vacuum_system_journal`) é interceptada antes da execução pelo nó `human_approval` usando `interrupt()`.
   - **Camada 2 (Invariante de Histórico):** Quando o operador rejeita uma ação via `Command(resume={"approved": False})`, o grafo sintetiza uma `ToolMessage` pareada ao `tool_call_id` pendente, preservando a integridade do histórico de mensagens e instruindo o agente a não insistir na ação negada.
   - **Camada 3 (Execução no Host):** O servidor MCP aplica *allowlists* estritas de unidades `systemd`, validação por regex contra injeção de argumentos, `shell=False` em `subprocess.run` e modo não-interativo (`sudo -n`).
4. **Persistência e Retomada entre Processos:** O `AsyncSqliteSaver` grava o estado completo de cada *super-step* em SQLite, permitindo inspecionar (`--inspect`) ou retomar execuções interrompidas.

---

## Estrutura Incremental do Projeto

| Arquivo | Etapa | Descrição |
| :--- | :--- | :--- |
| `step1_mcp_server.py` | Passo 1 | Servidor MCP v2 (`MCPServer`) expondo 4 ferramentas *read-only* (`get_system_metrics`, `get_failed_services`, `get_journal_logs`, `get_listening_ports`). |
| `step1_test_client.py` | Passo 1 | Cliente MCP `stdio` de validação de handshake, descoberta de esquemas e sanitização de entradas. |
| `step2_langgraph_readonly.py` | Passo 2 | Grafo ReAct explícito (`agent` ↔ `tools`) em LangGraph integrado a endpoints OpenAI-compatíveis (NVIDIA NIM). |
| `step3_mcp_server.py` | Passo 3 | Servidor MCP estendido com 3 ações mutáveis protegidas por *allowlist* e propagação de barramento D-Bus da sessão (`XDG_RUNTIME_DIR`). |
| `step3_langgraph_hitl.py` | Passo 3 | Cliente LangGraph com roteamento de risco, `interrupt()` / `Command(resume=...)` e `AsyncSqliteSaver`. |
| `step4_eval_harness.py` | Passo 4 | Suíte automatizada de testes determinísticos (`pytest` / CLI) e avaliação de trajetória *end-to-end* (`--live`). |

---

## Configuração e Execução

### 1. Instalação de Dependências

```bash
uv sync
cp .env.example .env
# Edite .env e preencha NVIDIA_API_KEY
```

### 2. Executar o Copiloto com Human-in-the-Loop

```bash
uv run --env-file .env step3_langgraph_hitl.py \
  --thread-id ops-session-01 \
  "Verifique os logs recentes do wireplumber.service e reinicie o serviço."
```

Inspecionar checkpoints persistidos em disco:

```bash
uv run --env-file .env step3_langgraph_hitl.py --thread-id ops-session-01 --inspect
```

### 3. Executar a Suíte de Avaliação

Testes determinísticos offline (allowlists MCP, bloqueio de rejeição HITL e retomada SQLite):

```bash
uv run pytest -v step4_eval_harness.py
```

Avaliação completa incluindo trajetória *live* no NVIDIA NIM:

```bash
uv run --env-file .env step4_eval_harness.py --live --output eval_report.json
```
