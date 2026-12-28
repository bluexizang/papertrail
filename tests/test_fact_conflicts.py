"""用独立模型名和实验条件验证强冲突及主动放弃判断的边界。"""

import unittest

from papertrail.fact_conflicts import detect_fact_conflict


def _check(text: str, passage: str) -> dict[str, str] | None:
    """将完整片段作为唯一摘录。"""
    return detect_fact_conflict(text, [passage], passage=passage)


class FactConflictsTest(unittest.TestCase):
    """所有样例均为本地合成事实，不需要数据库或模型。"""

    def test_epoch_conflicts(self) -> None:
        for text, passage in (
            ("Vega 训练了 9 轮。", "Vega was trained for 17 epochs."),
            (
                "Vega 训练了9轮。",
                "Vega trained for 17 epochs. Lyra trained for 9 epochs.",
            ),
            ("模型甲共训练了9轮。", "模型甲的训练轮数为17轮。"),
            ("Nova-2 trained for 9 epochs.", "We trained Nova-2 for 17 epochs."),
            ("Atlas 训练轮数是9。", "Atlas has been trained for 17 epochs."),
            (
                "Sun 在室外子集上训练了 9 轮。",
                "Sun trained for 17 epochs on the outdoor subset.",
            ),
            ("Flux 总共训练了 9 个 epoch。", "Flux was trained for\n17 epochs."),
        ):
            with self.subTest(text=text):
                result = _check(text, passage)
                self.assertIsNotNone(result)
                self.assertEqual(result["reason"], "training_epochs_conflict")
                self.assertIn("9 轮", result["message"])
                self.assertIn("17 轮", result["message"])

    def test_subset_conflicts(self) -> None:
        for text, passage in (
            (
                "Zephyr 在夜间子集上训练了 7 轮。",
                "On the daytime subset, Zephyr was trained for 7 epochs. "
                "The nighttime subset was not used.",
            ),
            (
                "模型乙使用室内子集训练了3轮。",
                "模型乙在室外子集上训练了3轮。未使用室内子集。",
            ),
            (
                "Nexus used the rainy subset for training.",
                "Nexus 未使用雨天子集进行训练。",
            ),
            (
                "Flux 使用了 Delta 子集训练。",
                "Flux did not use the Delta subset for training.",
            ),
            (
                "Argon 在验证子集训练了 5 轮。",
                "Argon never used the validation subset for training.",
            ),
        ):
            with self.subTest(text=text):
                result = _check(text, passage)
                self.assertIsNotNone(result)
                self.assertEqual(result["reason"], "excluded_subset_conflict")
                self.assertIn("未使用", result["message"])

    def test_ambiguous_claim(self) -> None:
        passage = "Vega was trained for 17 epochs."
        for text in (
            "Vega 训练了 17 轮。",
            "Vega2 训练了9轮。",
            "Vega 在测试子集上训练了9轮。",
            "Vega 至少训练了9轮。",
            "Vega 训练了9轮以上。",
            "Vega大约训练了9轮。",
            "Vega 训练了9步。",
            "Vega 训练了9小时。",
            "Vega 计划训练9轮。",
            "推断 Vega 训练了9轮。",
            "Vega 可能训练了9轮。",
            "Vega 训练了9轮？",
            "`Vega 训练了9轮。`",
            "Vega 训练了9轮，Orion 训练了17轮。",
            "Vega was trained for up to 9 epochs.",
            "Vega may have trained for 9 epochs.",
            "Vega was trained for 9 more epochs.",
            "Vega was trained for 9 iterations.",
            "Vega was trained for 9–17 epochs.",
            "Vega was trained for 9.5 epochs.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_check(text, passage))

    def test_ambiguous_evidence(self) -> None:
        for passage in (
            "Vega and Lyra trained for 17 epochs.",
            "Vega trained for 17 epochs. Lyra trained for 11 epochs.",
            "Vega trained for 17 epochs. Vega trained for 9 epochs.",
            "Vega was scheduled for 17 epochs but trained for 9 epochs.",
            "Vega 计划训练17轮，实际只训练了9轮。",
            "Vega 训练了不超过17轮。",
            "Vega trained for at least 17 epochs.",
            "Vega was trained for 17 epochs per run.",
            "Vega trained for 17 epochs on the test subset.",
            "`Vega trained for 17 epochs.`",
            "Vega trained for 17 batches.",
            "Vega was not trained for 17 epochs.",
        ):
            with self.subTest(passage=passage):
                self.assertIsNone(_check("Vega 训练了9轮。", passage))
        self.assertIsNone(
            _check("It trained for 9 epochs.", "It trained for 17 epochs.")
        )

    def test_subset_ambiguity(self) -> None:
        text = "Yara 在室内子集上训练了 6 轮。"
        base = "On the outdoor subset, Yara was trained for 6 epochs."
        for passage in (
            base,
            base + " The indoor subset was not used for testing.",
            base + " The indoor subset was not used alone.",
            base + " The indoor subset was not used by Orion.",
            base + " The indoor subset was not always used.",
            base + " The indoor subset was used.",
            base + " The rainy subset was not used.",
            "Yara 没有使用室内子集进行测试。",
            "Nova 未使用室内子集进行训练。",
            "Yara 并非没有使用室内子集进行训练。",
            "Yara may not have used the indoor subset for training.",
        ):
            with self.subTest(passage=passage):
                self.assertIsNone(_check(text, passage))
        self.assertIsNone(
            _check("Yara 使用了室内子集测试。", "Yara 未使用室内子集训练。")
        )

    def test_missing_partial_multiple_or_nonfactual(self) -> None:
        text = "Yara 训练了 6 轮。"
        passage = "Yara trained for 4 epochs."
        for quotes in ([], [""], [passage, passage], [passage, ""]):
            self.assertIsNone(detect_fact_conflict(text, quotes, passage=passage))
        self.assertIsNone(
            detect_fact_conflict(
                text, [passage], passage=passage + " Then training resumed."
            )
        )
        for section in ("推断", "假设", "计划", "Analysis"):
            self.assertIsNone(
                detect_fact_conflict(text, [passage], passage=passage, section=section)
            )
