import time
from datetime import datetime
from typing import Any

from rich.box import HEAVY, ROUNDED
from rich.console import Console
from rich.panel import Panel
from rich.style import Style
from rich.table import Table
from rich.text import Text

console = Console()

PROMPT_COLOR = "cyan"
RESPONSE_COLOR = "green"
ERROR_COLOR = "red"
META_COLOR = "dim"
ROLE_COLORS: dict[str, str] = {
    "system": "yellow",
    "user": "bright_cyan",
    "assistant": "bright_magenta",
    "tool": "bright_blue",
}
ROLE_ICONS: dict[str, str] = {
    "system": "[⚙]",
    "user": "[👤]",
    "assistant": "[🤖]",
    "tool": "[🔧]",
}


def _format_messages(messages: list[dict[str, Any]]) -> Table:
    table = Table(
        box=ROUNDED,
        show_header=False,
        expand=True,
        border_style=PROMPT_COLOR,
        padding=(0, 1),
    )
    table.add_column("role", style="bold", width=10, no_wrap=True)
    table.add_column("content", overflow="fold")

    for i, msg in enumerate(messages):
        role: str = msg.get("role", "unknown")
        content = msg.get("content", "")
        role_style = ROLE_COLORS.get(role, "white")
        role_icon = ROLE_ICONS.get(role, "")

        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        text_parts.append(str(part.get("text", "")))
                    elif part.get("type") == "image_url":
                        img_url = part.get("image_url", {}).get("url", "")
                        preview = img_url[:60] + "..." if len(img_url) > 60 else img_url
                        text_parts.append(f"[bold magenta]🖼 [IMAGE]:[/] {preview}")
                    else:
                        text_parts.append(f"[dim][{part.get('type', '?')}][/]")
            display = "\n".join(text_parts)
        else:
            display = str(content)

        role_label = f"{role_icon} [{role_style}]{role}[/]"
        table.add_row(role_label, display)
        if i < len(messages) - 1:
            table.add_section()

    return table


def log_prompt(
    model_key: str,
    provider: str,
    model_name: str,
    messages: list[dict[str, Any]],
) -> float:
    ts = time.time()
    now = datetime.now().strftime("%H:%M:%S")

    header = Text()
    header.append("📤 ", style="bold white")
    header.append("PROMPT ", style=f"bold {PROMPT_COLOR}")
    header.append(f"→ {model_key}", style=f"bold white")
    header.append(f"  [{provider}] {model_name}", style=META_COLOR)
    header.append(f"\n{'─' * 70}", style=META_COLOR)
    header.append(f"\n⏱ {now}", style=META_COLOR)

    msg_table = _format_messages(messages)

    panel = Panel(
        msg_table,
        title=header,
        title_align="left",
        border_style=PROMPT_COLOR,
        box=HEAVY,
        padding=(1, 2),
    )

    console.print()
    console.print(panel)
    console.print()

    return ts


def log_response(
    model_key: str,
    provider: str,
    model_name: str,
    content: Any,
    start_ts: float,
    finish_reason: str = "",
):
    elapsed = time.time() - start_ts
    now = datetime.now().strftime("%H:%M:%S")

    header = Text()
    header.append("📥 ", style="bold white")
    header.append("RESPONSE ", style=f"bold {RESPONSE_COLOR}")
    header.append(f"← {model_key}", style=f"bold white")
    header.append(f"  [{provider}] {model_name}", style=META_COLOR)
    header.append(f"\n{'─' * 70}", style=META_COLOR)
    header.append(f"\n⏱ {now}  ⚡ {elapsed:.2f}s", style=META_COLOR)
    if finish_reason:
        header.append(f"  🏁 {finish_reason}", style=META_COLOR)

    if isinstance(content, str):
        text = Text(content.strip())
    elif isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
                else:
                    text_parts.append(f"[{part.get('type', '?')}]")
        text = Text("\n".join(text_parts))
    else:
        text = Text(str(content))

    panel = Panel(
        text,
        title=header,
        title_align="left",
        border_style=RESPONSE_COLOR,
        box=HEAVY,
        padding=(1, 2),
    )

    console.print(panel)
    console.print()


def log_stream_chunk(
    model_key: str,
    provider: str,
    model_name: str,
    chunk_content: str,
):
    if chunk_content:
        console.print(
            Text(chunk_content, style=RESPONSE_COLOR),
            end="",
            markup=False,
        )


def log_stream_start(
    model_key: str,
    provider: str,
    model_name: str,
    messages: list[dict[str, Any]],
) -> float:
    ts = log_prompt(model_key, provider, model_name, messages)

    header = Text()
    header.append("📥 ", style="bold white")
    header.append("STREAM RESPONSE ", style=f"bold {RESPONSE_COLOR}")
    header.append(f"← {model_key}", style=f"bold white")
    header.append(f"  [{provider}] {model_name}", style=META_COLOR)
    header.append(f"\n{'─' * 70}", style=META_COLOR)

    console.print()
    console.print(Panel("", title=header, title_align="left", border_style=RESPONSE_COLOR, box=HEAVY, padding=(1, 2)))
    console.print()

    return ts


def log_stream_end(start_ts: float, content: str = ""):
    elapsed = time.time() - start_ts
    now = datetime.now().strftime("%H:%M:%S")

    footer = Text()
    footer.append("─" * 70, style=RESPONSE_COLOR)
    footer.append(f"\n⏱ {now}  ⚡ {elapsed:.2f}s  [STREAM END]", style=META_COLOR)

    console.print()
    console.print(footer)
    console.print()


def log_error(
    model_key: str,
    error_msg: str,
    elapsed: float = 0,
):
    now = datetime.now().strftime("%H:%M:%S")

    header = Text()
    header.append("❌ ", style="bold white")
    header.append("ERROR ", style=f"bold {ERROR_COLOR}")
    header.append(f"← {model_key}", style=f"bold white")
    header.append(f"\n{'─' * 70}", style=META_COLOR)
    header.append(f"\n⏱ {now}", style=META_COLOR)
    if elapsed:
        header.append(f"  ⚡ {elapsed:.2f}s", style=META_COLOR)

    panel = Panel(
        Text(error_msg, style=ERROR_COLOR),
        title=header,
        title_align="left",
        border_style=ERROR_COLOR,
        box=HEAVY,
        padding=(1, 2),
    )

    console.print()
    console.print(panel)
    console.print()


def log_route(
    features: dict[str, Any],
    target: str,
    fallback: list[str],
    rule_name: str = "",
):
    now = datetime.now().strftime("%H:%M:%S")

    table = Table(
        title=Text(f"🔀 ROUTE DECISION  ⏱ {now}", style="bold bright_yellow"),
        box=ROUNDED,
        border_style="yellow",
        show_header=True,
        expand=True,
        padding=(0, 1),
    )
    table.add_column("项目", style="bold cyan", width=14)
    table.add_column("内容", style="white")

    if rule_name:
        table.add_row("匹配规则", f"[bold green]{rule_name}[/]")
    table.add_row("内容特征", str(features))
    table.add_row("目标模型", f"[bold bright_green]→ {target}[/]")
    table.add_row("备用模型", ", ".join(fallback) if fallback else "[dim](无)[/]")

    console.print()
    console.print(table)
    console.print()
