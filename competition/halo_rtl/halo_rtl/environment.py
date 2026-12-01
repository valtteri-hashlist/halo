"""Halo Multi-Turn Hardware Design & Verification Environment (`halo_rtl`).

Subclasses Halo's `NativeToolUseEnvironment` and registers `halo_rtl` in Halo's
environment registry. Exposes 5 native tools (`write_rtl`, `run_lint`, `run_sim`,
`run_synth`, `submit_rtl`) over an isolated per-episode workspace where the hidden
testbench is never written or exposed. Populates `trajectory.info["sdpg_feedback"]`
with compact causal verification diagnostics for Causal Env-SDPG.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .verifier import (
    ToolPaths,
    VerificationReport,
    check_rtl_hygiene,
    format_lint_observation,
    format_sdpg_feedback,
    format_sim_observation,
    format_synth_observation,
    resolve_eda_tools,
    run_iverilog_sim,
    run_verilator_lint,
    run_yosys_synth,
    verify_rtl,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a senior RTL design and verification engineer. "
    "Implement or repair the requested Verilog-2001 module using the provided EDA tools:\n"
    "1. `write_rtl(code)` writes the full synthesizable Verilog-2001 source for `<module_name>.v`.\n"
    "2. `run_lint()` runs `verilator --lint-only -Wall` and reports exact warnings/errors.\n"
    "3. `run_sim()` compiles with `iverilog` and runs the hidden testbench, returning cycle-accurate mismatch diagnostics.\n"
    "4. `run_synth()` runs `yosys` synthesis to verify zero latches, zero combinational loops, and zero undriven nets.\n"
    "5. `submit_rtl()` finalizes your solution for grading.\n"
    "Always iterate until lint, simulation, and synthesis are 100% clean before calling `submit_rtl`."
)

RTL_TOOLS_OPENAI_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write_rtl",
            "description": "Write the complete synthesizable Verilog-2001 source code to `<module_name>.v` in the isolated workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Complete Verilog-2001 source code defining the target module.",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_lint",
            "description": "Run `verilator --lint-only -Wall` on the current `<module_name>.v` and return structured diagnostics.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sim",
            "description": "Compile with `iverilog` and execute `vvp` against the hidden testbench, returning pass/fail and first-N cycle mismatch diagnostics.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_synth",
            "description": "Run `yosys` synthesis (`read_verilog; hierarchy; proc; opt; check -assert; stat`) to check for latches, loops, undriven nets, and cell counts.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_rtl",
            "description": "Submit the current `<module_name>.v` as the final solution and end the episode for grading.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


@dataclass
class RTLEpisodeWorkspace:
    """Isolated per-episode RTL workspace; never stores the hidden testbench on disk."""

    module_name: str
    testbench_sv: str
    starter_code: str
    tools: ToolPaths
    timeout_s: float = 20.0
    work_dir: Path = field(init=False)
    submitted: bool = False
    writes: int = 0
    lint_calls: int = 0
    sim_calls: int = 0
    synth_calls: int = 0
    last_report: VerificationReport | None = None

    def __post_init__(self) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix=f"halo_rtl_ep_{self.module_name}_"))
        self.rtl_path.write_text(self.starter_code, encoding="utf-8")

    @property
    def rtl_path(self) -> Path:
        return self.work_dir / f"{self.module_name}.v"

    def current_rtl(self) -> str:
        return self.rtl_path.read_text(encoding="utf-8")

    def write_rtl(self, code: str) -> str:
        if not isinstance(code, str) or not code.strip():
            raise ValueError("write_rtl: code must be a non-empty Verilog string")
        self.rtl_path.write_text(code, encoding="utf-8")
        self.writes += 1
        hygiene = check_rtl_hygiene(code, self.module_name)
        line_count = len(code.splitlines())
        if hygiene:
            return (
                f"Wrote {self.module_name}.v ({line_count} lines). "
                f"WARNING — static hygiene violation(s): {'; '.join(hygiene)}"
            )
        return f"Wrote {self.module_name}.v ({line_count} lines)."

    def run_lint(self) -> str:
        self.lint_calls += 1
        res = run_verilator_lint(self.current_rtl(), self.module_name, tools=self.tools, timeout_s=self.timeout_s)
        return format_lint_observation(res)

    def run_sim(self) -> str:
        self.sim_calls += 1
        res = run_iverilog_sim(
            self.current_rtl(),
            self.testbench_sv,
            self.module_name,
            tools=self.tools,
            timeout_s=self.timeout_s,
        )
        return format_sim_observation(res)

    def run_synth(self) -> str:
        self.synth_calls += 1
        res = run_yosys_synth(self.current_rtl(), self.module_name, tools=self.tools, timeout_s=self.timeout_s)
        return format_synth_observation(res)

    def submit_rtl(self) -> str:
        self.submitted = True
        report = self.grade()
        return f"Submitted {self.module_name}.v.\n{format_sdpg_feedback(report)}"

    def grade(self) -> VerificationReport:
        report = verify_rtl(
            self.current_rtl(),
            self.testbench_sv,
            self.module_name,
            tools=self.tools,
            timeout_s=self.timeout_s,
        )
        self.last_report = report
        return report

    def dispatch_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "write_rtl":
            return self.write_rtl(arguments["code"])
        if name == "run_lint":
            return self.run_lint()
        if name == "run_sim":
            return self.run_sim()
        if name == "run_synth":
            return self.run_synth()
        if name == "submit_rtl":
            return self.submit_rtl()
        raise ValueError(f"Unknown RTL tool: {name!r}")

    def close(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)


def _try_import_halo():
    """Import Halo base classes when running inside a Halo runtime; return None in standalone CPU tooling."""
    try:
        from halo.environments.episodes.episode_keys import (
            COMPLETED_KEY,
            CONTEXT_KEY,
            EPISODE_INVALID_KEY,
            EPISODE_INVALID_REASON_KEY,
            EPISODE_SLICES_KEY,
        )
        from halo.environments.episodes.episode_scoring import EpisodeGrade
        from halo.environments.episodes.messages import StepOutcome, Trajectory
        from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
        from halo.environments.registry import register_environment
        from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
    except ImportError:
        return None
    return {
        "COMPLETED_KEY": COMPLETED_KEY,
        "CONTEXT_KEY": CONTEXT_KEY,
        "EPISODE_INVALID_KEY": EPISODE_INVALID_KEY,
        "EPISODE_INVALID_REASON_KEY": EPISODE_INVALID_REASON_KEY,
        "EPISODE_SLICES_KEY": EPISODE_SLICES_KEY,
        "EpisodeGrade": EpisodeGrade,
        "StepOutcome": StepOutcome,
        "Trajectory": Trajectory,
        "NativeToolUseEnvironment": NativeToolUseEnvironment,
        "register_environment": register_environment,
        "NativeTool": NativeTool,
        "NativeToolRegistry": NativeToolRegistry,
        "ToolParameter": ToolParameter,
    }


_HALO = _try_import_halo()

if _HALO is not None:
    _NativeToolUseEnvironment = _HALO["NativeToolUseEnvironment"]
    _EpisodeGrade = _HALO["EpisodeGrade"]
    _StepOutcome = _HALO["StepOutcome"]
    _Trajectory = _HALO["Trajectory"]
    _NativeTool = _HALO["NativeTool"]
    _NativeToolRegistry = _HALO["NativeToolRegistry"]
    _ToolParameter = _HALO["ToolParameter"]
    _COMPLETED_KEY = _HALO["COMPLETED_KEY"]
    _CONTEXT_KEY = _HALO["CONTEXT_KEY"]
    _EPISODE_INVALID_KEY = _HALO["EPISODE_INVALID_KEY"]
    _EPISODE_INVALID_REASON_KEY = _HALO["EPISODE_INVALID_REASON_KEY"]
    _EPISODE_SLICES_KEY = _HALO["EPISODE_SLICES_KEY"]

    class HaloRTLEnvironment(_NativeToolUseEnvironment):
        """Multi-turn Verilog-2001 hardware design & verification environment for Halo GRPO / Causal Env-SDPG."""

        DEFAULT_MAX_TURNS = 12
        DEFAULT_TOOL_SUCCESS_REWARD = 0.0
        DEFAULT_TOOL_ERROR_PENALTY = 0.0
        requires_answer = True

        SHAPING_COMPONENTS = ("lint_clean", "synth_clean", "submission")
        EPISODE_FACTS = ("submitted_rtl", "lint_clean", "synth_clean", "sim_passed")

        LENGTH_CUTOFF_NUDGE = (
            "Your previous turn was cut off before you made a tool call, so nothing was recorded. "
            "Call write_rtl, run_lint, run_sim, run_synth, or submit_rtl now."
        )
        LENGTH_CUTOFF_IN_CALL_NUDGE = (
            "Your previous turn reached its length limit while writing a tool call, so the call was not run. "
            "Make the tool call again, keeping reasoning out of RTL comments."
        )
        LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
            "Your previous turn reached its length limit while writing a tool call, so the call was not run. "
            "Make the tool call again, keeping working notes out of RTL comments."
        )
        EMPTY_TURN_NUDGE = (
            "Your previous turn ended without a tool call (a call written inside reasoning is not run). "
            "Call a verification tool or submit_rtl now."
        )
        EMPTY_TURN_NUDGE_NO_REASONING = (
            "Your previous turn ended without a tool call. Call a verification tool or submit_rtl now."
        )
        TOOLLESS_LENGTH_CUTOFF_NUDGE = LENGTH_CUTOFF_NUDGE
        TOOLLESS_EMPTY_TURN_NUDGE = EMPTY_TURN_NUDGE
        TOOLLESS_EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE_NO_REASONING
        TOOLLESS_LENGTH_CUTOFF_IN_CALL_NUDGE = LENGTH_CUTOFF_IN_CALL_NUDGE

        def __init__(
            self,
            *,
            system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
            eda_timeout_s: float = 20.0,
            lint_shaping_weight: float = 0.0,
            synth_shaping_weight: float = 0.0,
            submission_shaping_weight: float = 0.0,
            **kwargs: Any,
        ) -> None:
            self.eda_timeout_s = float(eda_timeout_s)
            self.lint_shaping_weight = float(lint_shaping_weight)
            self.synth_shaping_weight = float(synth_shaping_weight)
            self.submission_shaping_weight = float(submission_shaping_weight)
            self._eda_tools = resolve_eda_tools()
            self._workspaces: dict[int, RTLEpisodeWorkspace] = {}

            registry = _NativeToolRegistry()
            registry.register(
                _NativeTool(
                    name="write_rtl",
                    description="Write the complete synthesizable Verilog-2001 source code to <module_name>.v.",
                    parameters=[
                        _ToolParameter(
                            name="code",
                            type="string",
                            description="Complete Verilog-2001 source code defining the target module.",
                        )
                    ],
                    handler=self._tool_write_rtl,
                )
            )
            registry.register(
                _NativeTool(
                    name="run_lint",
                    description="Run verilator --lint-only -Wall on <module_name>.v.",
                    parameters=[],
                    handler=self._tool_run_lint,
                )
            )
            registry.register(
                _NativeTool(
                    name="run_sim",
                    description="Compile with iverilog and execute vvp against the hidden testbench.",
                    parameters=[],
                    handler=self._tool_run_sim,
                )
            )
            registry.register(
                _NativeTool(
                    name="run_synth",
                    description="Run yosys synthesis check for latches, combinational loops, and undriven nets.",
                    parameters=[],
                    handler=self._tool_run_synth,
                )
            )
            registry.register(
                _NativeTool(
                    name="submit_rtl",
                    description="Finalize and submit <module_name>.v for grading.",
                    parameters=[],
                    handler=self._tool_submit_rtl,
                )
            )
            super().__init__(tool_registry=registry, system_prompt=system_prompt, **kwargs)

        def verify_backend(self) -> None:
            super().verify_backend()
            self._eda_tools = resolve_eda_tools()

        def _active_ws(self) -> RTLEpisodeWorkspace:
            traj = self.active_trajectory()
            if traj is None:
                raise RuntimeError("RTL tool invoked outside an active episode")
            ws = traj.info.get("_rtl_workspace")
            if not isinstance(ws, RTLEpisodeWorkspace):
                raise RuntimeError("Active trajectory is missing its RTL workspace")
            return ws

        def _tool_write_rtl(self, code: str) -> str:
            return self._active_ws().write_rtl(code)

        def _tool_run_lint(self) -> str:
            return self._active_ws().run_lint()

        def _tool_run_sim(self) -> str:
            return self._active_ws().run_sim()

        def _tool_run_synth(self) -> str:
            return self._active_ws().run_synth()

        def _tool_submit_rtl(self) -> str:
            return self._active_ws().submit_rtl()

        def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> _Trajectory:
            ctx = context or {}
            module_name = ctx.get("module_name")
            testbench_sv = ctx.get("testbench_sv")
            starter_code = ctx.get("starter_code", "")
            if not module_name or not testbench_sv:
                raise ValueError(
                    "HaloRTLEnvironment requires 'module_name' and 'testbench_sv' in dataset context_fields"
                )
            ws = RTLEpisodeWorkspace(
                module_name=str(module_name),
                testbench_sv=str(testbench_sv),
                starter_code=str(starter_code),
                tools=self._eda_tools,
                timeout_s=self.eda_timeout_s,
            )
            traj = super()._reset_single(prompt, ctx)
            traj.info["_rtl_workspace"] = ws
            traj.info["module_name"] = str(module_name)
            traj.info[_EPISODE_SLICES_KEY] = {
                "family": str(ctx.get("family", "unknown")),
                "mode": str(ctx.get("mode", "unknown")),
                "difficulty": str(ctx.get("difficulty", "unknown")),
            }
            return traj

        def _register_episode(self, episode_id: int, trajectory: _Trajectory, context: dict[str, Any] | None):
            ws = trajectory.info.get("_rtl_workspace")
            if isinstance(ws, RTLEpisodeWorkspace):
                self._workspaces[episode_id] = ws
            return super()._register_episode(episode_id, trajectory, context)

        def _release_episode(self, episode_id: int) -> None:
            ws = self._workspaces.pop(episode_id, None)
            if ws is not None:
                ws.close()

        def _step_single(
            self, trajectory: _Trajectory, action: str, context: dict[str, Any] | None = None
        ) -> _StepOutcome:
            outcome = super()._step_single(trajectory, action, context)
            ws = outcome.trajectory.info.get("_rtl_workspace")
            if isinstance(ws, RTLEpisodeWorkspace) and ws.submitted and not outcome.done:
                outcome.trajectory.info[_COMPLETED_KEY] = True
                return outcome._replace(done=True)
            return outcome

        def _grade_episode(
            self, trajectory: _Trajectory, context: dict[str, Any] | None = None
        ) -> _EpisodeGrade:
            info = trajectory.info
            ws = info.get("_rtl_workspace")
            if not isinstance(ws, RTLEpisodeWorkspace):
                info[_EPISODE_INVALID_KEY] = True
                info[_EPISODE_INVALID_REASON_KEY] = "missing RTL workspace at grading time"
                return _EpisodeGrade(0.0)

            report = ws.last_report if (ws.submitted and ws.last_report is not None) else ws.grade()
            info["rtl_verified"] = report.to_dict()
            info["rtl_submitted"] = ws.submitted
            info["rtl_writes"] = ws.writes
            info["rtl_lint_calls"] = ws.lint_calls
            info["rtl_sim_calls"] = ws.sim_calls
            info["rtl_synth_calls"] = ws.synth_calls
            info["sdpg_feedback"] = format_sdpg_feedback(report)
            info["_submitted_rtl"] = ws.current_rtl()

            objective = 1.0 if report.passed else 0.0
            shaping = {
                "lint_clean": self.lint_shaping_weight if (report.hygiene_ok and report.lint.passed) else 0.0,
                "synth_clean": self.synth_shaping_weight if (report.hygiene_ok and report.synth.passed) else 0.0,
                "submission": self.submission_shaping_weight if ws.submitted else 0.0,
            }
            return _EpisodeGrade(objective=objective, shaping=shaping)

        def _final_answer(self, trajectory: _Trajectory) -> str | None:
            code = trajectory.info.get("_submitted_rtl")
            if not code:
                return None
            return f"```verilog\n{code}\n```"

        def _scoring_reference(self, trajectory: _Trajectory) -> str | None:
            ctx = trajectory.info.get(_CONTEXT_KEY) or {}
            gold = ctx.get("answer") or ctx.get("gold_rtl")
            return f"```verilog\n{gold}\n```" if gold else None

        def _episode_facts(self, trajectory: _Trajectory) -> frozenset[str]:
            rep = trajectory.info.get("rtl_verified") or {}
            facts: set[str] = set()
            if trajectory.info.get("rtl_submitted"):
                facts.add("submitted_rtl")
            if rep.get("lint_passed"):
                facts.add("lint_clean")
            if rep.get("synth_passed"):
                facts.add("synth_clean")
            if rep.get("sim_passed"):
                facts.add("sim_passed")
            return frozenset(facts)

        def rollout_metrics(self, trajectory: _Trajectory) -> dict[str, float]:
            metrics = super().rollout_metrics(trajectory)
            rep = trajectory.info.get("rtl_verified") or {}
            metrics["outcome/rtl_pass"] = 1.0 if rep.get("passed") else 0.0
            metrics["outcome/rtl_hygiene_ok"] = 1.0 if rep.get("hygiene_ok") else 0.0
            metrics["outcome/rtl_lint_clean"] = 1.0 if rep.get("lint_passed") else 0.0
            metrics["outcome/rtl_sim_pass"] = 1.0 if rep.get("sim_passed") else 0.0
            metrics["outcome/rtl_synth_clean"] = 1.0 if rep.get("synth_passed") else 0.0
            metrics["episode/rtl_writes"] = float(trajectory.info.get("rtl_writes", 0))
            metrics["episode/rtl_lint_calls"] = float(trajectory.info.get("rtl_lint_calls", 0))
            metrics["episode/rtl_sim_calls"] = float(trajectory.info.get("rtl_sim_calls", 0))
            metrics["episode/rtl_synth_calls"] = float(trajectory.info.get("rtl_synth_calls", 0))
            return metrics

    def register_halo_rtl_environment(*, override: bool = True) -> None:
        _HALO["register_environment"]("halo_rtl", lambda c: HaloRTLEnvironment(**c), override=override)

    register_halo_rtl_environment(override=True)
else:
    HaloRTLEnvironment = None  # type: ignore[assignment,misc]

    def register_halo_rtl_environment(*, override: bool = True) -> None:
        raise ImportError(
            "Halo is not installed in this Python environment. Install halo (with torch) to register HaloRTLEnvironment."
        )
