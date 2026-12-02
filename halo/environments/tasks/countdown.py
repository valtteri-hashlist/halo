"""Verifiable Countdown arithmetic RLVR task environment."""

import ast
import operator
import re
from fractions import Fraction
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeToolRegistry

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_ast(node: ast.AST, used: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, used)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        used.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left, used)
        right = _eval_ast(node.right, used)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("division by zero")
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError(f"Unsupported AST node {type(node).__name__}")


def verify_countdown_response(response: str, nums: list[int], target: int) -> bool:
    """Return True iff the last ``<answer>...</answer>`` uses ``nums`` exactly once and equals ``target``."""
    matches = _ANSWER_RE.findall(response)
    if not matches:
        return False
    expr = matches[-1].strip()
    if "=" in expr:
        parts = expr.split("=")
        if len(parts) != 2:
            return False
        expr, rhs = parts[0].strip(), parts[1].strip()
        try:
            rhs_val = int(rhs)
        except ValueError:
            return False
        if rhs_val != target:
            return False
    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        val = _eval_ast(tree, used)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return False
    return sorted(used) == sorted(nums) and val == Fraction(target)


class CountdownEnvironment(NativeToolUseEnvironment):
    """Single-turn verifiable arithmetic environment matching TinyZero / arXiv:2611.41862 Sec 4."""

    DEFAULT_MAX_TURNS = 1
    requires_answer = True

    def __init__(self, system_prompt: str | None = None, **kwargs):
        super().__init__(
            tool_registry=NativeToolRegistry(),
            system_prompt=system_prompt
            or (
                "You are a careful mathematical problem solver. Reason step by step, then put your final "
                "arithmetic expression inside `<answer>...</answer>`."
            ),
            **kwargs,
        )

    def _reset_single(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        ctx = context or {}
        if "nums" not in ctx or "target" not in ctx:
            raise ValueError("CountdownEnvironment requires 'nums' and 'target' fields in dataset context.")
        traj.info["nums"] = [int(x) for x in ctx["nums"]]
        traj.info["target"] = int(ctx["target"])
        return traj

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        return trajectory.info.get("target")

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        nums = trajectory.info.get("nums")
        target = trajectory.info.get("target")
        if nums is None or target is None:
            raise ValueError("CountdownEnvironment trajectory missing 'nums' or 'target'.")
        ok = verify_countdown_response(trajectory.info.get("final_response", ""), nums, target)
        return EpisodeGrade(1.0 if ok else 0.0)
