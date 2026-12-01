"""Isolated deterministic EDA verification engine for Halo RTL RL.

Runs Verilator lint, Icarus Verilog simulation against hidden testbenches,
Yosys synthesis/latch/loop checks, and static synthesizability hygiene checks.
Formats compact causal diagnostics for multi-turn tool feedback and Causal Env-SDPG.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LATCH_CELL_TYPES = frozenset({"$dlatch", "$adlatch", "$dlatchsr", "$sr"})
FF_CELL_TYPES = frozenset({"$dff", "$dffe", "$sdff", "$sdffe", "$sdffce", "$adff", "$adffe", "$aldff", "$aldffe"})

# Non-synthesizable or sandbox-escape constructs forbidden inside a DUT.
_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("system_finish", re.compile(r"\$(?:finish|stop|exit|fatal)\b")),
    ("system_file_io", re.compile(r"\$(?:readmem[bh]|fopen|fread|fscanf|fgets|fwrite|fdisplay|writemem[bh])\b")),
    ("system_plusargs", re.compile(r"\$(?:test\$plusargs|value\$plusargs)\b")),
    ("include_directive", re.compile(r"`include\b")),
    ("initial_block", re.compile(r"\binitial\b")),
    ("force_release", re.compile(r"\b(?:force|release)\b")),
    ("delay_control", re.compile(r"#\s*(?:\d+|\()")),
    ("timescale_hack", re.compile(r"`timescale\b")),
    ("verilator_lint_off", re.compile(r"verilator\s+lint_off")),
)

_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_COMMENT_LINE_RE = re.compile(r"//[^\n]*")
_VERILATOR_DIAG_RE = re.compile(r"^%(Error|Warning(?:-[A-Z0-9_]+)?):\s*(.*)$")
_YOSYS_LATCH_RE = re.compile(
    r"(?:Latch inferred|Creating\s+(?:latch|\$?[a-z]*latch[a-z]*\s+cell))\s+for\s+(?:signal\s+)?`?([^'\s]+)'?"
)
_YOSYS_LOOP_RE = re.compile(r"Warning:\s+Found logic loop.*")
_YOSYS_UNDRIVEN_RE = re.compile(r"Warning:\s+Wire\s+([^\s]+)\s+is used but has no driver")
_YOSYS_MULTIDRIVEN_RE = re.compile(r"Warning:\s+multiple conflicting drivers.*")
_YOSYS_CELL_LINE_COUNT_FIRST_RE = re.compile(r"^\s+(\d+)\s+(\$[a-zA-Z0-9_]+)\s*$")
_YOSYS_CELL_LINE_NAME_FIRST_RE = re.compile(r"^\s+(\$[a-zA-Z0-9_]+)\s+(\d+)\s*$")
_YOSYS_TOTAL_CELLS_RE = re.compile(r"^\s+(?:(\d+)\s+cells|Number of cells:\s+(\d+))\s*$")
_PASS_RE = re.compile(r"^PASS\s+total_cycles=(\d+)\s+checks=(\d+)\s*$")
_FAIL_RE = re.compile(r"^FAIL\s+mismatches=(\d+)\s+total_cycles=(\d+)\s+checks=(\d+)\s*$")
_MISMATCH_RE = re.compile(r"^MISMATCH\s+(.*)$")


@dataclass(frozen=True)
class ToolPaths:
    verilator: str
    iverilog: str
    vvp: str
    yosys: str


def resolve_eda_tools() -> ToolPaths:
    """Locate verilator, iverilog, vvp, and yosys or fail fast naming missing binaries."""
    names = ("verilator", "iverilog", "vvp", "yosys")
    found: dict[str, str] = {}
    missing: list[str] = []
    for name in names:
        path = shutil.which(name)
        if path is None:
            candidate = f"/opt/homebrew/bin/{name}"
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                path = candidate
        if path is None:
            missing.append(name)
        else:
            found[name] = path
    if missing:
        raise FileNotFoundError(f"Required EDA binaries not found on PATH: {', '.join(missing)}")
    return ToolPaths(**found)


def strip_verilog_comments(code: str) -> str:
    """Remove // and /* */ comments while preserving directives like verilator lint_off check separately."""
    no_block = _COMMENT_BLOCK_RE.sub("", code)
    return _COMMENT_LINE_RE.sub("", no_block)


def check_rtl_hygiene(code: str, module_name: str) -> list[str]:
    """Static check for non-synthesizable hacks, lint suppressions, and missing top module."""
    violations: list[str] = []
    if not code or not code.strip():
        return ["empty_rtl: no RTL code written"]

    if re.search(r"verilator\s+lint_off", code, re.IGNORECASE):
        violations.append("verilator_lint_off: lint suppression pragmas are forbidden")

    stripped = strip_verilog_comments(code)
    for tag, pattern in _FORBIDDEN_PATTERNS:
        if tag == "verilator_lint_off":
            continue
        match = pattern.search(stripped)
        if match is not None:
            violations.append(f"{tag}: forbidden non-synthesizable construct '{match.group(0).strip()}'")

    module_decl = re.compile(rf"\bmodule\s+{re.escape(module_name)}\b")
    if not module_decl.search(stripped):
        violations.append(f"missing_module: top module '{module_name}' not declared")

    return violations


def _scrub_paths(text: str, work_dir: Path, module_name: str) -> str:
    """Remove temporary host directory paths and any testbench path leaks."""
    text = text.replace(str(work_dir) + "/", "")
    text = text.replace(str(work_dir), "")
    text = re.sub(rf"tb_{re.escape(module_name)}\.sv:\d+:?", "<hidden_tb>:", text)
    return text


@dataclass(frozen=True)
class LintResult:
    passed: bool
    returncode: int
    diagnostics: list[str]
    raw_output: str


@dataclass(frozen=True)
class SimResult:
    passed: bool
    compiled: bool
    timed_out: bool
    total_cycles: int
    checks_run: int
    mismatch_count: int
    mismatches: list[str]
    compile_errors: list[str]
    raw_output: str


@dataclass(frozen=True)
class SynthResult:
    passed: bool
    returncode: int
    total_cells: int
    ff_cells: int
    latch_cells: int
    latch_signals: list[str]
    loops: list[str]
    undriven: list[str]
    multidriven: list[str]
    errors: list[str]
    cell_counts: dict[str, int] = field(default_factory=dict)
    raw_output: str = ""


@dataclass(frozen=True)
class VerificationReport:
    module_name: str
    hygiene_violations: list[str]
    lint: LintResult
    sim: SimResult
    synth: SynthResult

    @property
    def hygiene_ok(self) -> bool:
        return len(self.hygiene_violations) == 0

    @property
    def passed(self) -> bool:
        return self.hygiene_ok and self.lint.passed and self.sim.passed and self.synth.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "passed": self.passed,
            "hygiene_ok": self.hygiene_ok,
            "hygiene_violations": self.hygiene_violations,
            "lint_passed": self.lint.passed,
            "lint_diagnostics": self.lint.diagnostics,
            "sim_passed": self.sim.passed,
            "sim_compiled": self.sim.compiled,
            "sim_timed_out": self.sim.timed_out,
            "sim_total_cycles": self.sim.total_cycles,
            "sim_checks_run": self.sim.checks_run,
            "sim_mismatch_count": self.sim.mismatch_count,
            "sim_mismatches": self.sim.mismatches,
            "sim_compile_errors": self.sim.compile_errors,
            "synth_passed": self.synth.passed,
            "synth_total_cells": self.synth.total_cells,
            "synth_ff_cells": self.synth.ff_cells,
            "synth_latch_cells": self.synth.latch_cells,
            "synth_latch_signals": self.synth.latch_signals,
            "synth_loops": self.synth.loops,
            "synth_undriven": self.synth.undriven,
            "synth_multidriven": self.synth.multidriven,
            "synth_errors": self.synth.errors,
        }


def run_verilator_lint(
    rtl_code: str,
    module_name: str,
    *,
    tools: ToolPaths | None = None,
    timeout_s: float = 20.0,
) -> LintResult:
    """Run strict `verilator --lint-only -Wall` on RTL source in an isolated temp dir."""
    tools = tools or resolve_eda_tools()
    with tempfile.TemporaryDirectory(prefix="halo_rtl_lint_") as tmp:
        tmp_path = Path(tmp)
        dut_path = tmp_path / f"{module_name}.v"
        dut_path.write_text(rtl_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [tools.verilator, "--lint-only", "-Wall", str(dut_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return LintResult(
                passed=False,
                returncode=-1,
                diagnostics=[f"Verilator lint timed out after {timeout_s:.1f}s"],
                raw_output="",
            )

        combined = _scrub_paths((proc.stdout + "\n" + proc.stderr).strip(), tmp_path, module_name)
        diagnostics: list[str] = []
        for line in combined.splitlines():
            s = line.strip()
            if _VERILATOR_DIAG_RE.match(s):
                diagnostics.append(s)
        passed = proc.returncode == 0 and len(diagnostics) == 0
        return LintResult(
            passed=passed,
            returncode=proc.returncode,
            diagnostics=diagnostics,
            raw_output=combined,
        )


def run_iverilog_sim(
    rtl_code: str,
    testbench_sv: str,
    module_name: str,
    *,
    tools: ToolPaths | None = None,
    timeout_s: float = 20.0,
    max_mismatches: int = 8,
) -> SimResult:
    """Compile with iverilog and execute vvp against hidden testbench in an isolated temp dir."""
    tools = tools or resolve_eda_tools()
    with tempfile.TemporaryDirectory(prefix="halo_rtl_sim_") as tmp:
        tmp_path = Path(tmp)
        dut_path = tmp_path / f"{module_name}.v"
        tb_path = tmp_path / f"tb_{module_name}.sv"
        vvp_path = tmp_path / "sim.vvp"
        dut_path.write_text(rtl_code, encoding="utf-8")
        tb_path.write_text(testbench_sv, encoding="utf-8")

        try:
            comp = subprocess.run(
                [
                    tools.iverilog,
                    "-g2012",
                    "-s",
                    f"tb_{module_name}",
                    "-o",
                    str(vvp_path),
                    str(dut_path),
                    str(tb_path),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return SimResult(
                passed=False,
                compiled=False,
                timed_out=True,
                total_cycles=0,
                checks_run=0,
                mismatch_count=0,
                mismatches=[],
                compile_errors=[f"iverilog compile timed out after {timeout_s:.1f}s"],
                raw_output="",
            )

        comp_out = _scrub_paths((comp.stdout + "\n" + comp.stderr).strip(), tmp_path, module_name)
        if comp.returncode != 0 or not vvp_path.exists():
            errs = [ln.strip() for ln in comp_out.splitlines() if ln.strip()][:10]
            return SimResult(
                passed=False,
                compiled=False,
                timed_out=False,
                total_cycles=0,
                checks_run=0,
                mismatch_count=0,
                mismatches=[],
                compile_errors=errs or ["iverilog compilation failed"],
                raw_output=comp_out,
            )

        try:
            sim = subprocess.run(
                [tools.vvp, str(vvp_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return SimResult(
                passed=False,
                compiled=True,
                timed_out=True,
                total_cycles=0,
                checks_run=0,
                mismatch_count=0,
                mismatches=[],
                compile_errors=[],
                raw_output=f"Simulation timed out after {timeout_s:.1f}s (possible combinational loop or hang)",
            )

        sim_out = _scrub_paths((sim.stdout + "\n" + sim.stderr).strip(), tmp_path, module_name)
        mismatches: list[str] = []
        total_cycles = 0
        checks_run = 0
        mismatch_count = 0
        saw_pass = False
        for line in sim_out.splitlines():
            s = line.strip()
            m_pass = _PASS_RE.match(s)
            if m_pass:
                saw_pass = True
                total_cycles = int(m_pass.group(1))
                checks_run = int(m_pass.group(2))
                continue
            m_fail = _FAIL_RE.match(s)
            if m_fail:
                mismatch_count = int(m_fail.group(1))
                total_cycles = int(m_fail.group(2))
                checks_run = int(m_fail.group(3))
                continue
            m_mis = _MISMATCH_RE.match(s)
            if m_mis and len(mismatches) < max_mismatches:
                mismatches.append(m_mis.group(1))

        if mismatch_count == 0 and mismatches:
            mismatch_count = len(mismatches)

        passed = sim.returncode == 0 and saw_pass and mismatch_count == 0 and len(mismatches) == 0
        return SimResult(
            passed=passed,
            compiled=True,
            timed_out=False,
            total_cycles=total_cycles,
            checks_run=checks_run,
            mismatch_count=mismatch_count,
            mismatches=mismatches,
            compile_errors=[],
            raw_output=sim_out,
        )


def run_yosys_synth(
    rtl_code: str,
    module_name: str,
    *,
    tools: ToolPaths | None = None,
    timeout_s: float = 25.0,
) -> SynthResult:
    """Run Yosys elaboration, proc, opt, check -assert, and stat to detect latches/loops/undriven nets."""
    tools = tools or resolve_eda_tools()
    with tempfile.TemporaryDirectory(prefix="halo_rtl_synth_") as tmp:
        tmp_path = Path(tmp)
        dut_path = tmp_path / f"{module_name}.v"
        dut_path.write_text(rtl_code, encoding="utf-8")
        script = f"read_verilog {dut_path}; hierarchy -check -top {module_name}; proc; opt; check -assert; stat"
        try:
            proc = subprocess.run(
                [tools.yosys, "-p", script],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return SynthResult(
                passed=False,
                returncode=-1,
                total_cells=0,
                ff_cells=0,
                latch_cells=0,
                latch_signals=[],
                loops=[],
                undriven=[],
                multidriven=[],
                errors=[f"Yosys synthesis timed out after {timeout_s:.1f}s"],
            )

        combined = _scrub_paths((proc.stdout + "\n" + proc.stderr).strip(), tmp_path, module_name)
        latch_signals: list[str] = []
        loops: list[str] = []
        undriven: list[str] = []
        multidriven: list[str] = []
        errors: list[str] = []
        cell_counts: dict[str, int] = {}
        total_cells = 0

        for line in combined.splitlines():
            s = line.strip()
            if s.startswith("ERROR:"):
                errors.append(s)
            m_latch = _YOSYS_LATCH_RE.search(line)
            if m_latch:
                sig = m_latch.group(1).replace("\\", "")
                if sig not in latch_signals:
                    latch_signals.append(sig)
            if _YOSYS_LOOP_RE.search(line):
                loops.append(s)
            m_und = _YOSYS_UNDRIVEN_RE.search(line)
            if m_und:
                sig = m_und.group(1).replace("\\", "")
                if sig not in undriven:
                    undriven.append(sig)
            if _YOSYS_MULTIDRIVEN_RE.search(line):
                multidriven.append(s)
            m_tot = _YOSYS_TOTAL_CELLS_RE.match(line)
            if m_tot:
                total_cells = int(m_tot.group(1) or m_tot.group(2))
            m_cell_cf = _YOSYS_CELL_LINE_COUNT_FIRST_RE.match(line)
            if m_cell_cf:
                cnt, ctype = int(m_cell_cf.group(1)), m_cell_cf.group(2)
                cell_counts[ctype] = cell_counts.get(ctype, 0) + cnt
            else:
                m_cell_nf = _YOSYS_CELL_LINE_NAME_FIRST_RE.match(line)
                if m_cell_nf:
                    ctype, cnt = m_cell_nf.group(1), int(m_cell_nf.group(2))
                    cell_counts[ctype] = cell_counts.get(ctype, 0) + cnt

        latch_cells = sum(cnt for ctype, cnt in cell_counts.items() if ctype in LATCH_CELL_TYPES)
        ff_cells = sum(cnt for ctype, cnt in cell_counts.items() if ctype in FF_CELL_TYPES)
        passed = (
            proc.returncode == 0
            and len(errors) == 0
            and latch_cells == 0
            and len(latch_signals) == 0
            and len(loops) == 0
            and len(undriven) == 0
            and len(multidriven) == 0
        )
        return SynthResult(
            passed=passed,
            returncode=proc.returncode,
            total_cells=total_cells,
            ff_cells=ff_cells,
            latch_cells=latch_cells,
            latch_signals=latch_signals,
            loops=loops,
            undriven=undriven,
            multidriven=multidriven,
            errors=errors,
            cell_counts=cell_counts,
            raw_output=combined,
        )


def verify_rtl(
    rtl_code: str,
    testbench_sv: str,
    module_name: str,
    *,
    tools: ToolPaths | None = None,
    timeout_s: float = 20.0,
) -> VerificationReport:
    """Run full deterministic RTL verification: hygiene + Verilator lint + Icarus sim + Yosys synth."""
    tools = tools or resolve_eda_tools()
    hygiene = check_rtl_hygiene(rtl_code, module_name)
    lint = run_verilator_lint(rtl_code, module_name, tools=tools, timeout_s=timeout_s)
    sim = run_iverilog_sim(rtl_code, testbench_sv, module_name, tools=tools, timeout_s=timeout_s)
    synth = run_yosys_synth(rtl_code, module_name, tools=tools, timeout_s=timeout_s)
    return VerificationReport(
        module_name=module_name,
        hygiene_violations=hygiene,
        lint=lint,
        sim=sim,
        synth=synth,
    )


def format_lint_observation(lint: LintResult) -> str:
    if lint.passed:
        return "LINT PASS: 0 errors, 0 warnings (verilator --lint-only -Wall)."
    lines = ["LINT FAIL (verilator --lint-only -Wall):"]
    for diag in lint.diagnostics[:8]:
        lines.append(f"  {diag}")
    if not lint.diagnostics:
        lines.append(f"  returncode={lint.returncode}: {lint.raw_output[-400:]}")
    return "\n".join(lines)


def format_sim_observation(sim: SimResult) -> str:
    if sim.passed:
        return f"SIM PASS: {sim.checks_run} checks across {sim.total_cycles} cycles, 0 mismatches."
    if not sim.compiled:
        lines = ["SIM COMPILE FAIL (iverilog):"]
        for err in sim.compile_errors[:8]:
            lines.append(f"  {err}")
        return "\n".join(lines)
    if sim.timed_out:
        return f"SIM TIMEOUT: {sim.raw_output}"
    lines = [
        f"SIM FAIL: {sim.mismatch_count} mismatch(es) across {sim.total_cycles} cycles ({sim.checks_run} checks)."
    ]
    for mis in sim.mismatches[:6]:
        lines.append(f"  MISMATCH {mis}")
    if not sim.mismatches:
        lines.append("  Simulation terminated without PASS banner (possible premature stop or runtime error).")
    return "\n".join(lines)


def format_synth_observation(synth: SynthResult) -> str:
    if synth.passed:
        return (
            f"SYNTH PASS (yosys): {synth.total_cells} cells, {synth.ff_cells} FFs, "
            f"0 latches, 0 combinational loops, 0 undriven nets."
        )
    lines = ["SYNTH FAIL (yosys):"]
    if synth.latch_signals or synth.latch_cells:
        sigs = ", ".join(synth.latch_signals) if synth.latch_signals else "<unnamed>"
        lines.append(f"  INFERRED LATCHES ({synth.latch_cells} cell(s)): {sigs}")
    for loop in synth.loops[:4]:
        lines.append(f"  COMBINATIONAL LOOP: {loop}")
    if synth.undriven:
        lines.append(f"  UNDRIVEN NETS: {', '.join(synth.undriven[:6])}")
    for md in synth.multidriven[:4]:
        lines.append(f"  MULTI-DRIVEN: {md}")
    for err in synth.errors[:6]:
        lines.append(f"  {err}")
    if len(lines) == 1:
        lines.append(f"  returncode={synth.returncode}")
    return "\n".join(lines)


def format_sdpg_feedback(report: VerificationReport) -> str:
    """Build a concise, high-density causal diagnostic summary for Causal Env-SDPG teacher conditioning."""
    parts: list[str] = []
    status = "PASS" if report.passed else "FAIL"
    parts.append(
        f"VERDICT={status} | hygiene={'OK' if report.hygiene_ok else 'FAIL'} "
        f"| lint={'OK' if report.lint.passed else 'FAIL'} "
        f"| sim={'OK' if report.sim.passed else 'FAIL'} "
        f"| synth={'OK' if report.synth.passed else 'FAIL'}"
    )
    if report.hygiene_violations:
        parts.append("HYGIENE_CAUSE: " + "; ".join(report.hygiene_violations[:4]))
    if not report.lint.passed:
        top_lint = report.lint.diagnostics[:4] or [f"rc={report.lint.returncode}"]
        parts.append("LINT_CAUSE: " + " | ".join(top_lint))
    if not report.sim.passed:
        if not report.sim.compiled:
            parts.append("SIM_COMPILE_CAUSE: " + " | ".join(report.sim.compile_errors[:4]))
        elif report.sim.timed_out:
            parts.append("SIM_CAUSE: simulation timed out (hang or combinational loop)")
        elif report.sim.mismatches:
            parts.append("SIM_FIRST_MISMATCHES:\n" + "\n".join(f"  {m}" for m in report.sim.mismatches[:3]))
        else:
            parts.append("SIM_CAUSE: exited without PASS marker")
    if not report.synth.passed:
        synth_causes: list[str] = []
        if synth_sigs := report.synth.latch_signals:
            synth_causes.append(f"latches=[{', '.join(synth_sigs[:4])}]")
        elif report.synth.latch_cells:
            synth_causes.append(f"latch_cells={report.synth.latch_cells}")
        if report.synth.loops:
            synth_causes.append(f"loops={len(report.synth.loops)}")
        if report.synth.undriven:
            synth_causes.append(f"undriven=[{', '.join(report.synth.undriven[:4])}]")
        if report.synth.multidriven:
            synth_causes.append(f"multidriven={len(report.synth.multidriven)}")
        if report.synth.errors:
            synth_causes.append("errors=" + " | ".join(report.synth.errors[:3]))
        parts.append("SYNTH_CAUSE: " + ("; ".join(synth_causes) or f"rc={report.synth.returncode}"))
    return "\n".join(parts)
