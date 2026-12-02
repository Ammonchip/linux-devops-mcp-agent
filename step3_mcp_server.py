import logging
import os
import re
import subprocess
import sys
from typing import Literal

import psutil
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("linux-devops-mcp")

mcp = MCPServer("linux-devops-diagnostics")

UNIT_PATTERN = re.compile(r"^[a-zA-Z0-9_@.-]+$")
VACUUM_SIZE_PATTERN = re.compile(r"^[1-9][0-9]{0,3}[KMG]$")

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

ALLOWED_USER_UNITS = {
    "pipewire.service",
    "wireplumber.service",
    "xdg-desktop-portal.service",
    "plasma-plasmashell.service",
}

ALLOWED_SYSTEM_UNITS = {
    "bluetooth.service",
    "NetworkManager.service",
    "systemd-resolved.service",
    "docker.service",
    "cups.service",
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


class MutatingActionReport(BaseModel):
    action: str
    target: str
    scope: Literal["user", "system"]
    success: bool
    exit_code: int
    stdout: str
    stderr: str
    post_check_status: str


def _run_cmd(
    args: list[str],
    timeout: int = 15,
    user_bus: bool = False,
) -> tuple[int, str, str]:
    """Executa subprocesso sem shell intermediario, com locale neutro e D-Bus opcional."""
    env = {**os.environ, "LC_ALL": "C"}
    if user_bus:
        uid = os.getuid()
        runtime_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
        env["XDG_RUNTIME_DIR"] = runtime_dir
        env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={runtime_dir}/bus")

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
    """[READ-ONLY] Coleta metricas em tempo real de CPU, Load Average, RAM, Swap e discos."""
    cpu_total = psutil.cpu_percent(interval=0.2)
    load_1, load_5, load_15 = os.getloadavg()
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()

    seen_devices: set[str] = set()
    disks: list[DiskPartitionMetric] = []
    for part in psutil.disk_partitions(all=False):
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
    """[READ-ONLY] Lista unidades systemd em estado failed no sistema."""
    _, stdout, stderr = _run_cmd(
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
        description="Nome da unit systemd opcional (ex: 'bluetooth.service', 'NetworkManager.service').",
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
    """[READ-ONLY] Consulta logs recentes do systemd journal com filtro opcional por unit e severidade."""
    if unit is not None:
        unit = unit.strip()
        if not unit:
            unit = None
        elif not UNIT_PATTERN.match(unit):
            raise ToolError(f"Nome de unit invalido: {unit!r}")

    if priority is not None:
        priority = priority.strip().lower()
        if priority not in ALLOWED_PRIORITIES:
            raise ToolError(
                f"Prioridade invalida: {priority!r}. Use uma de: {sorted(ALLOWED_PRIORITIES)}"
            )

    safe_lines = max(1, min(lines, 200))
    cmd = ["journalctl", "--no-pager", "-n", str(safe_lines), "-o", "short-iso"]

    if unit:
        cmd.extend(["-u", unit])
    if priority:
        cmd.extend(["-p", priority])

    _, stdout, stderr = _run_cmd(cmd)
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
    """[READ-ONLY] Lista sockets TCP/UDP em estado LISTEN no host usando ss."""
    flag_map = {"all": "-tulnp", "tcp": "-tlnp", "udp": "-ulnp"}
    if protocol not in flag_map:
        raise ToolError(f"Protocolo invalido: {protocol!r}")

    _, stdout, stderr = _run_cmd(["ss", flag_map[protocol]])
    lines = stdout.splitlines() if stdout else []
    socket_count = max(0, len(lines) - 1)

    return ListeningPortsReport(
        protocol=protocol,
        socket_count=socket_count,
        raw_output=stdout if stdout else stderr,
    )


@mcp.tool()
def restart_user_service(
    unit: str = Field(
        description=(
            "Nome exato da unit systemd de usuario permitida: "
            + ", ".join(sorted(ALLOWED_USER_UNITS))
        )
    ),
) -> MutatingActionReport:
    """[MUTABLE] Reinicia um servico systemd da sessao do usuario (sem sudo) dentro da allowlist."""
    clean_unit = unit.strip()
    if clean_unit not in ALLOWED_USER_UNITS:
        raise ToolError(
            f"Unit de usuario nao permitida: {clean_unit!r}. "
            f"Permitidas: {sorted(ALLOWED_USER_UNITS)}"
        )

    code, stdout, stderr = _run_cmd(
        ["systemctl", "--user", "restart", clean_unit],
        user_bus=True,
    )
    _, state_out, state_err = _run_cmd(
        ["systemctl", "--user", "is-active", clean_unit],
        user_bus=True,
    )

    return MutatingActionReport(
        action="systemctl --user restart",
        target=clean_unit,
        scope="user",
        success=(code == 0),
        exit_code=code,
        stdout=stdout,
        stderr=stderr,
        post_check_status=state_out or state_err or "unknown",
    )


@mcp.tool()
def restart_system_service(
    unit: str = Field(
        description=(
            "Nome exato da unit systemd do sistema permitida: "
            + ", ".join(sorted(ALLOWED_SYSTEM_UNITS))
        )
    ),
) -> MutatingActionReport:
    """[MUTABLE] Reinicia um servico systemd global via sudo nao-interativo (sudo -n) dentro da allowlist."""
    clean_unit = unit.strip()
    if clean_unit not in ALLOWED_SYSTEM_UNITS:
        raise ToolError(
            f"Unit de sistema nao permitida: {clean_unit!r}. "
            f"Permitidas: {sorted(ALLOWED_SYSTEM_UNITS)}"
        )

    code, stdout, stderr = _run_cmd(["sudo", "-n", "systemctl", "restart", clean_unit])
    if code != 0 and "password is required" in stderr.lower():
        stderr = (
            f"{stderr} | Dica: configure NOPASSWD em /etc/sudoers.d/mcp-devops para "
            f"'/usr/bin/systemctl restart {clean_unit}' se desejar automacao sem senha."
        )

    _, state_out, state_err = _run_cmd(["systemctl", "is-active", clean_unit])

    return MutatingActionReport(
        action="sudo -n systemctl restart",
        target=clean_unit,
        scope="system",
        success=(code == 0),
        exit_code=code,
        stdout=stdout,
        stderr=stderr,
        post_check_status=state_out or state_err or "unknown",
    )


@mcp.tool()
def vacuum_system_journal(
    retain_size: str = Field(
        default="500M",
        description="Tamanho maximo de logs a manter no journal (ex: '200M', '500M', '1G').",
    ),
) -> MutatingActionReport:
    """[MUTABLE] Compacta logs antigos do systemd journal mantendo apenas o limite especificado."""
    clean_size = retain_size.strip().upper()
    if not VACUUM_SIZE_PATTERN.match(clean_size):
        raise ToolError(
            f"Formato invalido para retain_size: {retain_size!r}. Use padrao como '200M' ou '1G'."
        )

    code, stdout, stderr = _run_cmd(
        ["sudo", "-n", "journalctl", f"--vacuum-size={clean_size}"]
    )
    _, usage_out, _ = _run_cmd(["journalctl", "--disk-usage"])

    return MutatingActionReport(
        action=f"sudo -n journalctl --vacuum-size={clean_size}",
        target="systemd-journald",
        scope="system",
        success=(code == 0),
        exit_code=code,
        stdout=stdout,
        stderr=stderr,
        post_check_status=usage_out or "unknown",
    )


if __name__ == "__main__":
    logger.info("Iniciando servidor MCP linux-devops-diagnostics (read-only + mutable) via stdio...")
    mcp.run(transport="stdio")
