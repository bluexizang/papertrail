"""用合成回执与脱敏指标验证同题对照，不依赖模型或私人工作区。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_flash_pilot as pilot


class FlashPilotTests(unittest.TestCase):
    """核对评分边界、来源绑定、计量和已发布的配对得失。"""

    def test_integer_is_only_a_diagnostic(self) -> None:
        case = dict(answer="123", source="XYZ", old="135")
        raw = '{"answer":123,"source":"XYZ"}'
        row = pilot.memory_scores(case, raw, "stop")
        self.assertFalse(row["exact"])
        self.assertTrue(row["integer_exact"])
        self.assertFalse(pilot.memory_scores(case, raw, "length")["integer_exact"])
        self.assertFalse(
            pilot.memory_scores(case, raw.replace("XYZ", "AAA"), "stop")[
                "integer_exact"
            ]
        )
        for text in ("true", "123.0", "1.23e2", "null", "-0", "-123", "1234567890"):
            with self.subTest(text=text):
                result = pilot.memory_scores(case, raw.replace("123", text), "stop")
                self.assertFalse(result["integer_valid"])
        for changed in (
            raw.replace("123", '1,"answer":123'),
            raw.replace("123", '123,"extra":"ok"'),
            raw.replace('"XYZ"', "1"),
            raw.replace("123", '"0123"'),
        ):
            self.assertFalse(
                pilot.memory_scores(case, changed, "stop")["integer_valid"]
            )

    def test_conflicting_and_empty_ledger_are_refused(self) -> None:
        prompt = [{"role": "user", "content": "fixture"}]
        request = pilot.paper.digest(pilot._body(prompt))
        response = dict(
            model=pilot.MODEL,
            reasoning=False,
            done_reason="stop",
            elapsed_ms=7,
            content="{}",
            input_tokens=20,
            output_tokens=1,
            cache_hit_tokens=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                pilot.receipts(folder, [])
            attempt = folder / "01.attempt.json"
            receipt = folder / "01.result.json"
            attempt.write_text(json.dumps(dict(request=request)), encoding="utf8")
            entry = dict(
                response=response,
                request=request,
                checksum=pilot.paper.digest([request, response]),
            )
            receipt.write_text(json.dumps(entry), encoding="utf8")
            self.assertEqual(pilot._read_pair(folder, 1, prompt)[0], response)
            with self.assertRaises(ValueError):
                pilot._read_pair(folder, 1, [])
            response["content"] = "swapped"
            receipt.write_text(json.dumps(entry), encoding="utf8")
            with self.assertRaises(ValueError):
                pilot._read_pair(folder, 1, prompt)

    def test_no_resubmission_option(self) -> None:
        with (
            patch.object(
                pilot.sys, "argv", ["check_flash_pilot", "--submit-through", "28"]
            ),
            patch("argparse.ArgumentParser.error", side_effect=SystemExit(2)),
            patch.object(pilot, "replay") as replay,
            self.assertRaises(SystemExit),
        ):
            pilot.main()
        replay.assert_not_called()

    def test_ties_and_excluded_fields(self) -> None:
        rows = {"1": {"grounded_joint": True, "content": "PRIVATE"}}
        result = pilot.compare(rows, rows, ("grounded_joint",))
        self.assertNotIn("PRIVATE", str(result))
        changes = result["flash_vs_local"]["grounded_joint"]
        self.assertEqual(changes["exact_two_sided_p"], 1.0)
        self.assertEqual(changes["ties"], 1)

    def test_reconstruct_published_pairing(self) -> None:
        result = json.loads(pilot.REPORT.read_text(encoding="utf8"))
        self.assertEqual(result["attempted"], 28)
        self.assertEqual(result["normal_stops"], result["completed"])
        self.assertEqual(result["completed"], 28)
        for arm, n in [("paper", 16), ("memory", 12)]:
            record = result[arm]
            self.assertEqual(len(record["items"]), n)
            pairs = [
                {k: item[side] for k, item in record["items"].items()}
                for side in ("local", "flash")
            ]
            rebuilt = pilot.compare(*pairs, tuple(record["flash"]))
            self.assertEqual(rebuilt["flash_vs_local"], record["flash_vs_local"])
            for side in ("local", "flash"):
                for name, value in record[side].items():
                    self.assertAlmostEqual(rebuilt[side][name], value)
        joint = result["paper"]["flash_vs_local"]["grounded_joint"]
        self.assertEqual(joint["gain"], ["5", "7", "14"])
        self.assertEqual(joint["loss"], ["3"])
        self.assertEqual(joint["exact_two_sided_p"], 0.625)
        self.assertEqual(result["memory"]["flash"]["exact"], 6)
        self.assertEqual(result["memory"]["flash"]["integer_exact"], 12)
        self.assertEqual(result["memory"]["local"]["integer_exact"], 3)
