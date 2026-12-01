"""End-to-end real-EDA verification tests for halo_rtl."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

from halo_rtl.environment import RTL_TOOLS_OPENAI_SCHEMA, RTLEpisodeWorkspace
from halo_rtl.eval_rtl import main as eval_main
from halo_rtl.families import ALL_FAMILIES, IN_DIST_FAMILIES, OOD_HELD_OUT_FAMILIES
from halo_rtl.families.common import compute_param_key
from halo_rtl.generator import check_split_disjointness, generate_fresh_ood, generate_standard_splits
from halo_rtl.spec_ingest import ingest_markdown_to_task
from halo_rtl.verifier import check_rtl_hygiene, format_sdpg_feedback, resolve_eda_tools, verify_rtl

ROOT = Path(__file__).resolve().parent.parent


class TestHaloRTL(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tools = resolve_eda_tools()

    def test_eda_tools_available(self) -> None:
        self.assertTrue(Path(self.tools.verilator).exists())
        self.assertTrue(Path(self.tools.iverilog).exists())
        self.assertTrue(Path(self.tools.vvp).exists())
        self.assertTrue(Path(self.tools.yosys).exists())

    def test_standard_splits_counts_and_disjointness(self) -> None:
        splits = generate_standard_splits(seed=2026)
        self.assertEqual(len(splits["train"]), 240)
        self.assertEqual(len(splits["eval"]), 60)
        self.assertEqual(len(splits["ood_family"]), 36)
        check_split_disjointness(splits["train"], splits["eval"], splits["ood_family"])

        train_fams = {t.family for t in splits["train"]}
        eval_fams = {t.family for t in splits["eval"]}
        ood_fams = {t.family for t in splits["ood_family"]}
        self.assertEqual(train_fams, set(IN_DIST_FAMILIES))
        self.assertEqual(eval_fams, set(IN_DIST_FAMILIES))
        self.assertEqual(ood_fams, set(OOD_HELD_OUT_FAMILIES))

        train_pkeys = {compute_param_key(t.family, t.params) for t in splits["train"]}
        eval_pkeys = {compute_param_key(t.family, t.params) for t in splits["eval"]}
        self.assertEqual(len(train_pkeys & eval_pkeys), 0)

    def test_fresh_seed_determinism_and_uniqueness(self) -> None:
        a = generate_fresh_ood(seed=7777, count=12)
        b = generate_fresh_ood(seed=7777, count=12)
        c = generate_fresh_ood(seed=8888, count=12)
        self.assertEqual([t.spec_hash for t in a], [t.spec_hash for t in b])
        self.assertNotEqual([t.spec_hash for t in a], [t.spec_hash for t in c])
        self.assertEqual({t.family for t in a}, set(ALL_FAMILIES.keys()))

    def test_episode_workspace_lifecycle_and_isolation(self) -> None:
        tasks = generate_fresh_ood(seed=1337, count=6)
        for task in tasks:
            ws = RTLEpisodeWorkspace(
                module_name=task.module_name,
                testbench_sv=task.testbench_sv,
                starter_code=task.starter_code,
                tools=self.tools,
            )
            wdir = ws.work_dir
            try:
                # Hidden testbench must never exist inside agent workspace
                files = [p.name for p in wdir.iterdir()]
                self.assertEqual(files, [f"{task.module_name}.v"])

                # Starter must fail sim or lint/synth with actionable diagnostics
                sim_bad = ws.run_sim()
                rep_bad = ws.grade()
                self.assertFalse(rep_bad.passed, f"Starter unexpectedly passed for {task.task_id}")
                fb_bad = format_sdpg_feedback(rep_bad)
                self.assertIn("VERDICT=FAIL", fb_bad)
                self.assertTrue(
                    "MISMATCH" in sim_bad or "LINT_CAUSE" in fb_bad or "SYNTH_CAUSE" in fb_bad,
                    f"Missing causal diagnostic for {task.task_id}: {fb_bad}",
                )

                # Write gold RTL -> lint, sim, synth, submit all pass
                wr_msg = ws.write_rtl(task.gold_rtl)
                self.assertNotIn("WARNING", wr_msg)
                self.assertIn("LINT PASS", ws.run_lint())
                self.assertIn("SIM PASS", ws.run_sim())
                self.assertIn("SYNTH PASS", ws.run_synth())
                sub_msg = ws.submit_rtl()
                self.assertTrue(ws.submitted)
                self.assertIn("VERDICT=PASS", sub_msg)
                self.assertIsNotNone(ws.last_report)
                assert ws.last_report is not None
                self.assertTrue(ws.last_report.passed)
            finally:
                ws.close()
            self.assertFalse(wdir.exists())

    def test_anti_goodhart_hygiene_and_latch_detection(self) -> None:
        task = generate_fresh_ood(seed=4242, count=1, families=("sync_fifo",))[0]
        # 1. $finish hack
        hack_finish = task.starter_code.replace("endmodule", "    initial $finish;\nendmodule")
        rep_fin = verify_rtl(hack_finish, task.testbench_sv, task.module_name, tools=self.tools)
        self.assertFalse(rep_fin.passed)
        self.assertFalse(rep_fin.hygiene_ok)
        self.assertFalse(rep_fin.sim.passed)

        # 2. #delay + lint_off + `include hack
        hack_misc = '/* verilator lint_off WIDTH */\n`include "tb.sv"\n' + task.starter_code.replace(
            "assign ", "assign #1 "
        )
        violations = check_rtl_hygiene(hack_misc, task.module_name)
        tags = {v.split(":")[0] for v in violations}
        self.assertIn("verilator_lint_off", tags)
        self.assertIn("include_directive", tags)
        self.assertIn("delay_control", tags)

        # 3. Inferred latch caught by Yosys with exact signal name in sdpg_feedback
        latch_dut = """module latch_test (
    input  wire       en,
    input  wire [3:0] d,
    output reg  [3:0] q
);
    always @(*) begin
        if (en) q = d;
    end
endmodule
"""
        tb = '`timescale 1ns/1ps\nmodule tb_latch_test; initial begin $display("PASS total_cycles=1 checks=1"); $finish; end endmodule\n'
        rep_latch = verify_rtl(latch_dut, tb, "latch_test", tools=self.tools)
        self.assertFalse(rep_latch.passed)
        self.assertFalse(rep_latch.synth.passed)
        self.assertGreater(rep_latch.synth.latch_cells, 0)
        self.assertIn("latch_test.q", rep_latch.synth.latch_signals)
        fb = format_sdpg_feedback(rep_latch)
        self.assertIn("latches=[latch_test.q]", fb)

    def test_whitecircle_policies_schema(self) -> None:
        pol_path = ROOT / "halo_rtl" / "whitecircle_rtl_policies.json"
        data = json.loads(pol_path.read_text(encoding="utf-8"))
        self.assertIn("rtl_integrity", data)
        self.assertIn("rtl_quality", data)
        self.assertIn("repetition", data)
        total_rules = 0
        for cat, rules in data.items():
            self.assertIsInstance(rules, list, f"{cat} must be a list")
            for rule in rules:
                total_rules += 1
                self.assertEqual(set(rule.keys()), {"name", "flagged_content", "allowed_content"})
                self.assertTrue(len(rule["flagged_content"]) >= 2)
                self.assertTrue(len(rule["allowed_content"]) >= 1)
        self.assertGreaterEqual(total_rules, 6)

    def test_firecrawl_spec_ingest_offline(self) -> None:
        sample_md = """# Motorola SPI Bus Specification (Mode 2)
        Serial Peripheral Interface with CPOL=1 and CPHA=0.
        Transfers 16-bit words MSB-first over MOSI and MISO with active-low CS_N.
        """
        spec, task = ingest_markdown_to_task(
            source_url="https://example.org/open-spi-spec",
            title="Open SPI Mode 2 Spec",
            markdown=sample_md,
            seed=2026,
        )
        self.assertEqual(spec.family, "protocol_fsm")
        self.assertEqual(task.params["cpol"], 1)
        self.assertEqual(task.params["cpha"], 0)
        self.assertEqual(task.params["data_w"], 16)
        rep = verify_rtl(task.gold_rtl, task.testbench_sv, task.module_name, tools=self.tools)
        self.assertTrue(rep.passed, format_sdpg_feedback(rep))

    def test_halo_environment_contract_ast(self) -> None:
        """Verify HaloRTLEnvironment defines every required Halo NativeToolUseEnvironment hook."""
        env_src = (ROOT / "halo_rtl" / "environment.py").read_text(encoding="utf-8")
        tree = ast.parse(env_src)
        cls_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "HaloRTLEnvironment"]
        self.assertEqual(len(cls_nodes), 1)
        methods = {n.name for n in cls_nodes[0].body if isinstance(n, ast.FunctionDef)}
        for required in (
            "__init__",
            "verify_backend",
            "_reset_single",
            "_register_episode",
            "_release_episode",
            "_step_single",
            "_grade_episode",
            "_final_answer",
            "_scoring_reference",
            "_episode_facts",
            "rollout_metrics",
        ):
            self.assertIn(required, methods, f"Missing required Halo method: {required}")
        self.assertNotIn("_compute_reward", methods)
        self.assertIn('register_environment"]("halo_rtl"', env_src)
        self.assertIn('info["sdpg_feedback"]', env_src)
        self.assertEqual(len(RTL_TOOLS_OPENAI_SCHEMA), 5)

    def test_three_seed_eval_harness_gold_and_starter(self) -> None:
        splits = generate_standard_splits(seed=2026)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_jsonl = tmp_path / "eval.jsonl"
            ood_fam_jsonl = tmp_path / "ood_family.jsonl"
            eval_jsonl.write_text(
                "\n".join(json.dumps(t.to_record()) for t in splits["eval"][:10]) + "\n",
                encoding="utf-8",
            )
            ood_fam_jsonl.write_text(
                "\n".join(json.dumps(t.to_record()) for t in splits["ood_family"][:10]) + "\n",
                encoding="utf-8",
            )
            gold_json = tmp_path / "gold_eval.json"
            gold_md = tmp_path / "gold_eval.md"
            rc = eval_main(
                [
                    "--backend",
                    "gold",
                    "--model",
                    "gold-oracle",
                    "--eval-jsonl",
                    str(eval_jsonl),
                    "--ood-family-jsonl",
                    str(ood_fam_jsonl),
                    "--fresh-seed",
                    "5555",
                    "--fresh-count",
                    "6",
                    "--seeds",
                    "101",
                    "202",
                    "303",
                    "--limit",
                    "5",
                    "--concurrency",
                    "4",
                    "--out-json",
                    str(gold_json),
                    "--out-md",
                    str(gold_md),
                ]
            )
            self.assertEqual(rc, 0)
            gdata = json.loads(gold_json.read_text(encoding="utf-8"))
            for sname in ("fixed_eval", "ood_family", "fresh_ood_s5555"):
                o = gdata["splits"][sname]["overall"]
                self.assertEqual(o["pass_at_1"], 1.0, f"{sname} gold pass@1 != 1.0")
                self.assertEqual(o["pass_at_3"], 1.0, f"{sname} gold pass@3 != 1.0")
                self.assertEqual(o["lint_clean_rate"], 1.0)
                self.assertEqual(o["synth_clean_rate"], 1.0)
            self.assertIn("## Split Summary", gold_md.read_text(encoding="utf-8"))

            starter_json = tmp_path / "starter_eval.json"
            rc2 = eval_main(
                [
                    "--backend",
                    "starter",
                    "--model",
                    "starter-baseline",
                    "--eval-jsonl",
                    str(eval_jsonl),
                    "--fresh-seed",
                    "5555",
                    "--fresh-count",
                    "6",
                    "--seeds",
                    "101",
                    "202",
                    "303",
                    "--limit",
                    "5",
                    "--concurrency",
                    "4",
                    "--out-json",
                    str(starter_json),
                ]
            )
            self.assertEqual(rc2, 0)
            sdata = json.loads(starter_json.read_text(encoding="utf-8"))
            for sname in ("fixed_eval", "fresh_ood_s5555"):
                o = sdata["splits"][sname]["overall"]
                self.assertEqual(o["pass_at_1"], 0.0)
                self.assertEqual(o["pass_at_3"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
