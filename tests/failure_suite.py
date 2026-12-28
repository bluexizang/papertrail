"""复用现有回归，生成可追溯的离线异常评测报告。"""

from __future__ import annotations

import json
import os
import time
import unittest
import uuid
from datetime import datetime, timezone
from typing import Any

from papertrail import __version__
from papertrail.config import ROOT

CASES = {
    (
        "tests.test_harness.HarnessTests."
        "test_parallel_failure_preserves_sibling_and_skips_write"
    ): "并行读取异常保留成功证据并停止后续写入",
    (
        "tests.test_harness.HarnessTests."
        "test_parallel_missing_first_receipt_resumes_only_first"
    ): "同批前项中断时恢复不重放已完成后项",
    (
        "tests.test_storage_retrieval.StorageTests."
        "test_concurrent_first_open"
    ): "多线程同时首次初始化任务库和会话库",
    (
        "tests.test_storage_retrieval.StorageTests."
        "test_archive_rollback"
    ): "租约失效回滚保留待写事件",
    (
        "tests.test_storage_retrieval.RetrievalTests."
        "test_interrupted_index_rebuilt"
    ): "向量派生索引中断后重建",
    (
        "tests.test_harness.HarnessTests."
        "test_repeated_reads_pause_and_can_resume_with_existing_evidence"
    ): "相同读取循环检测与保留证据续跑",
    (
        "tests.test_harness.HarnessTests."
        "test_unknown_tool_fields_are_rejected_before_execution"
    ): "未知参数不进入 MCP 执行",
    (
        "tests.test_quality.QualityRegressionTests."
        "test_auto_search_recovers_from_vector_timeout_without_losing_scope"
    ): "向量超时同范围降级与显式 Dense 失败保留",
    (
        "tests.test_quality.QualityRegressionTests."
        "test_mcp_rejects_non_object_structured_response"
    ): "损坏 MCP 结构化返回被拒绝",
    (
        "tests.test_harness.HarnessTests."
        "test_verify_resume_does_not_resubmit_already_staged_respond"
    ): "校验节点中断后不重提已提交草稿",
    (
        "tests.test_harness.HarnessTests."
        "test_verify_pause_keeps_draft_feedback_and_resumes_same_turn"
    ): "校验退回后预算暂停与同轮恢复",
    (
        "tests.test_web_jobs.FrontendFailureTests."
        "test_failed_research_keeps_feedback_visible_and_clears_active_state"
    ): "桌面失败反馈可见与运行标记清理",
    (
        "tests.test_web_jobs.JobTests."
        "test_failed_job_has_actionable_feedback_and_queue_continues"
    ): "单个任务失败不阻塞队列与凭据脱敏",
    (
        "tests.test_harness.HarnessTests."
        "test_timeout_retains_unknown_usage_and_resumes_same_turn"
    ): "模型超时与未知用量",
    (
        "tests.test_harness.HarnessTests."
        "test_stream_disconnect_preserves_fragments_without_final_answer"
    ): "SSE 中途断流",
    (
        "tests.test_harness.HarnessTests."
        "test_empty_and_malformed_responses_fail_without_tool_execution"
    ): "空回复与损坏工具 JSON",
    (
        "tests.test_harness.HarnessTests."
        "test_failed_model_resume_does_not_repeat_completed_tool"
    ): "模型失败后的工具去重",
    (
        "tests.test_harness.HarnessTests."
        "test_partial_tool_batch_resume_only_runs_pending_call"
    ): "工具部分失败与续跑",
    (
        "tests.test_harness.HarnessTests."
        "test_business_commit_ahead_of_graph_checkpoint_does_not_repeat_tool"
    ): "业务提交与图检查点之间故障",
    (
        "tests.test_harness.HarnessTests."
        "test_hard_exit_after_tool_commit_recovers_after_lease_expiry"
    ): "子进程硬退出与租约恢复",
    (
        "tests.test_harness.HarnessTests.test_stream_and_cancel_are_recorded"
    ): "用户取消与状态保存",
    (
        "tests.test_harness.HarnessTests."
        "test_truncated_tool_response_is_saved_without_execution"
    ): "截断回复不执行半份工具",
    (
        "tests.test_harness.HarnessTests.test_turn_token_budget_grant_resumes_same_turn"
    ): "预算追加后原轮次续跑",
    (
        "tests.test_terminal.TerminalExperienceTests."
        "test_failure_feedback_explains_timeout_and_recovery_without_secrets"
    ): "终端失败提示与恢复操作",
    (
        "tests.test_web_jobs.JobTests.test_reboot_preserves_interrupted_and_queued_jobs"
    ): "桌面重启与任务保留",
    (
        "tests.test_web_jobs.JobTests."
        "test_retry_before_first_checkpoint_restarts_original_question"
    ): "首个检查点前失败",
}


def run_failure_suite() -> int:
    """运行指定异常场景，保存逐例结果和合成 trace。

    Returns
    -------
    int
        全部通过时为 0，存在失败、错误或跳过时为 1。
    """
    directory = ROOT / "outputs/evaluations/failures" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    rows: list[dict[str, Any]] = []

    class Result(unittest.TextTestResult):
        def startTest(self, test: unittest.TestCase) -> None:
            self.started = time.perf_counter()
            self.current = {
                "id": test.id(),
                "scenario": CASES.get(test.id(), test.id()),
                "status": "passed",
                "details": [],
            }
            super().startTest(test)

        def addFailure(self, test: unittest.TestCase, err: Any) -> None:
            self.current["status"] = "failed"
            self.current["details"].append(self._exc_info_to_string(err, test))
            super().addFailure(test, err)

        def addError(self, test: unittest.TestCase, err: Any) -> None:
            self.current["status"] = "error"
            self.current["details"].append(self._exc_info_to_string(err, test))
            super().addError(test, err)

        def addSkip(self, test: unittest.TestCase, reason: str) -> None:
            self.current.update(status="skipped", details=[reason])
            super().addSkip(test, reason)

        def addSubTest(self, test: unittest.TestCase, subtest: Any, err: Any) -> None:
            if err:
                self.current["status"] = "failed"
                self.current["details"].append(self._exc_info_to_string(err, test))
            super().addSubTest(test, subtest, err)

        def stopTest(self, test: unittest.TestCase) -> None:
            self.current["duration_seconds"] = time.perf_counter() - self.started
            artifact = directory / "traces" / test._testMethodName
            self.current["traces"] = [
                str(path.relative_to(directory))
                for path in artifact.glob("*/runs/*/trace.json")
            ]
            rows.append(self.current)
            super().stopTest(test)

    previous = os.environ.get("PAPERTRAIL_TEST_ARTIFACTS")
    os.environ["PAPERTRAIL_TEST_ARTIFACTS"] = str(directory / "traces")
    try:
        suite = unittest.defaultTestLoader.loadTestsFromNames(list(CASES))
        result = unittest.TextTestRunner(verbosity=2, resultclass=Result).run(suite)
    finally:
        if previous is None:
            os.environ.pop("PAPERTRAIL_TEST_ARTIFACTS", None)
        else:
            os.environ["PAPERTRAIL_TEST_ARTIFACTS"] = previous
    passed = sum(row["status"] == "passed" for row in rows)
    report = {
        "version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evidence": "合成资料与脚本模型；真实 LangGraph、SQLite、终端和进程硬退出",
        "passed": passed,
        "total": len(CASES),
        "cases": rows,
        "limitations": [
            "硬退出恢复测试快进了五分钟租约时钟",
            "未使用真实 API 故障或断电",
        ],
    }
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 异常回归结果",
        "",
        f"通过 {passed}/{len(CASES)}。",
        "",
        "| 场景 | 状态 | 秒 |",
        "| --- | --- | ---: |",
    ]
    lines += [
        f"| {row['scenario']} | {row['status']} | {row['duration_seconds']:.2f} |"
        for row in rows
    ]
    lines += ["", report["evidence"], "", *report["limitations"]]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"异常回归报告：{directory / 'report.md'}")
    return 0 if result.wasSuccessful() and passed == len(CASES) else 1
