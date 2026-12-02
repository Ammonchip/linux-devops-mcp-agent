import logging
import os
import re
import subprocess
import sys
from typing import Literal

import psutil
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

# Transporte stdio exige que stdout fique exclusivo para JSON-RPC.
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("linux-devops-mcp")

mcp = MCPServer("linux-devops-diagnostics")

UNIT_PATTERN = re.compile(r"^[a-zA-Z0-9_@.-]+$")
ALLOWED_PRIORITIES = {
    "emerg",
    "alert",
    "crit",
    "err",
    "warning",
    "notice",
    "info",
    "debug",
}


class DiskPartitionMetric(BaseModel):
    device: str
    mountpoint: str
    fstype: str
    total_gb: float
    used_gb: float
    free_gb: float
    percent: float


class SystemMetricsReport(BaseModel):
    cpu_percent_total: float
    cpu_count_logical: int
    load_avg_1m_5m_15m: list[float]
    ram_total_gb: float
    ram_used_gb: float
    ram_available_gb: float
    ram_percent: float
    swap_total_gb: float
    swap_used_gb: float
    swap_percent: float
    disks: list[DiskPartitionMetric]


class FailedServicesReport(BaseModel):
    failed_count: int
    units: list[str]
    raw_output: str


class JournalLogsReport(BaseModel):
    unit: str | None
    priority: str | None
    lines_requested: int
    logs: str
    stderr_notice: str | None = None


class ListeningPortsReport(BaseModel):
    protocol: str
    socket_count: int
    raw_output: str


def _run_readonly_cmd(args: list[str], timeout: int = 10) -> tuple[int, str, str]:
    """Executa comandos de leitura sem shell intermediario e com locale neutro."""
    env = {**os.environ, "LC_ALL": "C"}
    proc = subprocess.run(
        args,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


@mcp.tool()
def get_system_metrics() -> SystemMetricsReport:
    """Coleta metricas em tempo real de CPU, Load Average, RAM, Swap e particoes de disco."""
    cpu_total = psutil.cpu_percent(interval=0.2)
    load_1, load_5, load_15 = os.getloadavg()
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()

    seen_devices: set[str] = set()
    disks: list[DiskPartitionMetric] = []
    for part in psutil.disk_partitions(all=False):
        # Evita duplicatas de subvolumes Btrfs (comum no CachyOS) mantendo o ponto principal
        if part.device in seen_devices:
            continue
        try:
            usage = psutil.disk_usage(part.mountpoint)
        except PermissionError:
            continue
        seen_devices.add(part.device)
        disks.append(
            DiskPartitionMetric(
                device=part.device,
                mountpoint=part.mountpoint,
                fstype=part.fstype,
                total_gb=round(usage.total / (1024**3), 2),
                used_gb=round(usage.used / (1024**3), 2),
                free_gb=round(usage.free / (1024**3), 2),
                percent=usage.percent,
            )
        )

    return SystemMetricsReport(
        cpu_percent_total=cpu_total,
        cpu_count_logical=psutil.cpu_count(logical=True) or 1,
        load_avg_1m_5m_15m=[round(load_1, 2), round(load_5, 2), round(load_15, 2)],
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_used_gb=round(vm.used / (1024**3), 2),
        ram_available_gb=round(vm.available / (1024**3), 2),
        ram_percent=vm.percent,
        swap_total_gb=round(sw.total / (1024**3), 2),
        swap_used_gb=round(sw.used / (1024**3), 2),
        swap_percent=sw.percent,
        disks=disks,
    )


@mcp.tool()
def get_failed_services() -> FailedServicesReport:
    """Lista unidades systemd em estado failed no sistema."""
    _, stdout, stderr = _run_readonly_cmd(
        ["systemctl", "--failed", "--plain", "--no-legend", "--no-pager"]
    )
    output = stdout or stderr
    units: list[str] = []
    if stdout:
        for line in stdout.splitlines():
            parts = line.split()
            if parts:
                units.append(parts[0])

    return FailedServicesReport(
        failed_count=len(units),
        units=units,
        raw_output=output if output else "0 failed units.",
    )


@mcp.tool()
def get_journal_logs(
    unit: str | None = Field(
        default=None,
        description="Nome da unit systemd opcional (ex: 'NetworkManager.service', 'docker.service').",
    ),
    priority: str | None = Field(
        default="err",
        description="Nivel minimo de severidade: emerg, alert, crit, err, warning, notice, info, debug.",
    ),
    lines: int = Field(
        default=30,
        ge=1,
        le=200,
        description="Quantidade maxima de linhas recentes (1 a 200).",
    ),
) -> JournalLogsReport:
    """Consulta logs recentes do systemd journal com filtro opcional por unit e severidade."""
    if unit is not None:
        unit = unit.strip()
        if not unit:
            unit = None
        elif not UNIT_PATTERN.match(unit):
            raise ValueError(f"Nome de unit invalido: {unit!r}")

    if priority is not None:
        priority = priority.strip().lower()
        if priority not in ALLOWED_PRIORITIES:
            raise ValueError(
                f"Prioridade invalida: {priority!r}. Use uma de: {sorted(ALLOWED_PRIORITIES)}"
            )

    safe_lines = max(1, min(lines, 200))
    cmd = ["journalctl", "--no-pager", "-n", str(safe_lines), "-o", "short-iso"]

    if unit:
        cmd.extend(["-u", unit])
    if priority:
        cmd.extend(["-p", priority])

    _, stdout, stderr = _run_readonly_cmd(cmd)
    return JournalLogsReport(
        unit=unit,
        priority=priority,
        lines_requested=safe_lines,
        logs=stdout if stdout else "(nenhuma entrada encontrada para os filtros informados)",
        stderr_notice=stderr if stderr else None,
    )


@mcp.tool()
def get_listening_ports(
    protocol: Literal["all", "tcp", "udp"] = Field(
        default="all",
        description="Filtro de protocolo de rede: 'all', 'tcp' ou 'udp'.",
    ),
) -> ListeningPortsReport:
    """Lista sockets TCP/UDP em estado LISTEN no host usando ss."""
    flag_map = {
        "all": "-tulnp",
        "tcp": "-tlnp",
        "udp": "-ulnp",
    }
    if protocol not in flag_map:
        raise ValueError(f"Protocolo invalido: {protocol!r}")

    _, stdout, stderr = _run_readonly_cmd(["ss", flag_map[protocol]])
    lines = stdout.splitlines() if stdout else []
    # Desconta o cabecalho da tabela do ss
    socket_count = max(0, len(lines) - 1)

    return ListeningPortsReport(
        protocol=protocol,
        socket_count=socket_count,
        raw_output=stdout if stdout else stderr,
    )


if __name__ == "__main__":
    logger.info("Iniciando servidor MCP linux-devops-diagnostics via stdio...")
    mcp.run(transport="stdio")
