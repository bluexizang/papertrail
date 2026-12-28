"""验证矩阵真实终端工作流以及验收器本身的拒绝条件。"""

from __future__ import annotations

import unittest

from scripts import check_matrix_workflow as workflow


class MatrixWorkflowTests(unittest.TestCase):
    """仅使用临时合成文献，避免访问私人项目和在线模型。"""

    def test_terminal_stages(self) -> None:
        """重开三次终端，模拟拒绝提示后仍写入的错误，要求验收器检出。"""
        stages = workflow.run_workflow()
        checks = workflow.evaluate(stages)
        self.assertEqual(len(checks), 24)
        for case, passed in checks.items():
            with self.subTest(case=case):
                self.assertTrue(passed, case)
        stages[-1]["output"]["最终详情"] += "\n人工 v2 · PT_DENIED"
        self.assertFalse(workflow.evaluate(stages)["未越权落盘"])

    def test_invalid_offsets(self) -> None:
        """即便原文相同，也要拒绝错误的页码和超出实际文字的区间。"""
        pages = ["test", "test"]
        line = "第 2 页 · 片段 2 [0,4) · 原文 · test"
        self.assertEqual(workflow._quotes(line, pages), ["test"])
        for wrong in ("第 1 页", "[0,5)", "tent"):
            old = {"第 1 页": "第 2 页", "[0,5)": "[0,4)", "tent": "test"}[wrong]
            self.assertEqual(workflow._quotes(line.replace(old, wrong), pages), [])

    def test_ambiguous_confirmation(self) -> None:
        """不能将两次预览混合或从普通说明文字中合成确认码。"""
        cmd = "/project matrix-edit-save 0123456789abcdef a OA 1 '值' 3 备注"
        for text in ["帮助 " + cmd, cmd + "\n" + cmd, "未匹配"]:
            with self.assertRaises(RuntimeError):
                workflow._confirm(text)
