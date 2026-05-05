#!/usr/bin/env python3
"""
自动化 API 文档与兼容性检测 Agent
支持：多 Agent 协作、长链推理、变更兼容性分析
依赖：pip install langgraph langchain-openai pyyaml jinja2 gitpython
"""

import os
import json
import yaml
import tempfile
from typing import Dict, List, Any, TypedDict, Annotated
from pathlib import Path
import git

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ================== 配置 ==================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key")
MODEL_NAME = "gpt-4o-mini"  # 可替换为 gpt-3.5-turbo 等
REPO_PATH = "./sample_repo"  # 示例 Git 仓库路径
API_SPEC_PATH = "openapi.yaml"  # 仓库内的相对路径

# ================== 状态定义 ==================
class AgentState(TypedDict):
    repo_path: str
    old_spec: Dict[str, Any]
    new_spec: Dict[str, Any]
    changes: List[Dict[str, Any]]      # 结构化变更
    compatibility_report: str          # 长链推理结果
    pr_comment: str                    # 准备发布的评论
    final_action: str                  # "pass", "warn", "block"

# ================== 多 Agent 定义 ==================
class ScanningAgent:
    """扫描 Agent：从 Git 仓库获取新旧版本的 OpenAPI 规范"""
    @staticmethod
    def run(repo_path: str, spec_path: str) -> tuple[Dict, Dict]:
        # 模拟获取当前版本 HEAD 和前一个 commit 的 spec
        # 真实场景可用 git show commit:path 读取
        repo = git.Repo(repo_path)
        current_commit = repo.head.commit
        parent_commit = current_commit.parents[0] if current_commit.parents else None
        
        def read_spec(commit):
            try:
                blob = commit.tree / spec_path
                content = blob.data_stream.read().decode('utf-8')
                if spec_path.endswith(('.yaml', '.yml')):
                    return yaml.safe_load(content)
                else:
                    return json.loads(content)
            except:
                return None
        
        new_spec = read_spec(current_commit)
        old_spec = read_spec(parent_commit) if parent_commit else None
        if not old_spec:
            # 若无父 commit，则假设空 spec
            old_spec = {"paths": {}}
        return old_spec, new_spec

class DiffAnalyzer:
    """差异分析 Agent：对比两个 OpenAPI，提取结构化变更"""
    @staticmethod
    def run(old: Dict, new: Dict) -> List[Dict]:
        changes = []
        old_paths = old.get("paths", {})
        new_paths = new.get("paths", {})
        
        # 检测新增/删除的 endpoint
        for path in set(old_paths) | set(new_paths):
            if path not in old_paths:
                changes.append({"type": "added", "path": path, "methods": list(new_paths[path].keys())})
            elif path not in new_paths:
                changes.append({"type": "deleted", "path": path, "methods": list(old_paths[path].keys())})
            else:
                # 检测 method 级别变更
                old_methods = old_paths[path]
                new_methods = new_paths[path]
                for method in set(old_methods) | set(new_methods):
                    if method not in old_methods:
                        changes.append({"type": "added_method", "path": path, "method": method})
                    elif method not in new_methods:
                        changes.append({"type": "deleted_method", "path": path, "method": method})
                    else:
                        # 检测参数/响应变更（简化示例）
                        old_params = old_methods[method].get("parameters", [])
                        new_params = new_methods[method].get("parameters", [])
                        # 检测参数是否被删除或修改
                        old_param_names = {p["name"] for p in old_params if "name" in p}
                        new_param_names = {p["name"] for p in new_params if "name" in p}
                        removed = old_param_names - new_param_names
                        added = new_param_names - old_param_names
                        if removed:
                            changes.append({"type": "param_removed", "path": path, "method": method, "params": list(removed)})
                        if added:
                            changes.append({"type": "param_added", "path": path, "method": method, "params": list(added)})
        return changes

class CompatibilityReasoner:
    """兼容性推理 Agent：使用 LLM 进行长链推理，评估每个变更的风险等级"""
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
    
    def run(self, changes: List[Dict]) -> str:
        if not changes:
            return "无变更，完全兼容。"
        
        prompt = f"""
你是一个 API 兼容性专家。下面的列表描述了从旧版到新版 OpenAPI 规范的变更。
请逐一分析每个变更是否会导致**破坏性变更**（即旧客户端调用会出错）。
按照以下步骤进行长链推理：
1. 判断该变更的本质（新增、删除、修改）。
2. 考虑使用的 HTTP 方法、路径参数 vs 查询参数。
3. 分析对现有客户端的影响：如果客户端未适配，会得到什么错误（404、400、500等）。
4. 给出风险等级：致命（必须阻止发布）、高（强烈建议通知调用方）、中（兼容但需注意）、低（安全）。

变更列表：
{json.dumps(changes, indent=2)}

请输出 Markdown 格式的报告，包含每个变更的推理过程和最终结论。
最后给出总体建议：PASS / WARN / BLOCK。
"""
        response = self.llm.invoke([SystemMessage(content="你是 API 设计评审专家。"), HumanMessage(content=prompt)])
        return response.content

class ReviewerNotifier:
    """评审通知 Agent：生成 PR 评论 + 决定 CI 是否阻断"""
    @staticmethod
    def run(compatibility_report: str) -> tuple[str, str]:
        # 简单从报告中提取总体建议
        if "BLOCK" in compatibility_report.upper():
            final_action = "block"
            comment = "🚨 **兼容性检测阻断**：以下变更会导致破坏性影响，请修复后再合并。\n\n" + compatibility_report
        elif "WARN" in compatibility_report.upper():
            final_action = "warn"
            comment = "⚠️ **兼容性警告**：建议通知下游服务方，可继续合并但请注意风险。\n\n" + compatibility_report
        else:
            final_action = "pass"
            comment = "✅ **兼容性检测通过**：未发现破坏性变更。\n\n" + compatibility_report
        return comment, final_action

class ValidatorAgent:
    """闭环验证 Agent（可选）：运行旧客户端的测试用例对新 spec 模拟调用"""
    @staticmethod
    def run(new_spec: Dict) -> str:
        # 模拟：调用预定义的 mock 测试集
        # 真实场景可运行 Postman/Newman 或自定义 HTTP 客户端
        return "模拟验证完成：所有旧调用场景通过（假设）。"

# ================== LangGraph 工作流 ==================
def build_graph():
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0, api_key=OPENAI_API_KEY)
    scanning = ScanningAgent()
    diff = DiffAnalyzer()
    reasoner = CompatibilityReasoner(llm)
    notifier = ReviewerNotifier()
    validator = ValidatorAgent()
    
    def scan_node(state: AgentState) -> AgentState:
        old, new = scanning.run(state["repo_path"], API_SPEC_PATH)
        state["old_spec"] = old
        state["new_spec"] = new
        return state
    
    def diff_node(state: AgentState) -> AgentState:
        changes = diff.run(state["old_spec"], state["new_spec"])
        state["changes"] = changes
        return state
    
    def reason_node(state: AgentState) -> AgentState:
        report = reasoner.run(state["changes"])
        state["compatibility_report"] = report
        return state
    
    def notify_node(state: AgentState) -> AgentState:
        comment, action = notifier.run(state["compatibility_report"])
        state["pr_comment"] = comment
        state["final_action"] = action
        return state
    
    def validate_node(state: AgentState) -> AgentState:
        # 仅在通过或警告时运行验证，阻断时不需要
        if state["final_action"] != "block":
            validator.run(state["new_spec"])
        return state
    
    # 构建图
    workflow = StateGraph(AgentState)
    workflow.add_node("scan", scan_node)
    workflow.add_node("diff", diff_node)
    workflow.add_node("reason", reason_node)
    workflow.add_node("notify", notify_node)
    workflow.add_node("validate", validate_node)
    
    workflow.set_entry_point("scan")
    workflow.add_edge("scan", "diff")
    workflow.add_edge("diff", "reason")
    workflow.add_edge("reason", "notify")
    workflow.add_edge("notify", "validate")
    workflow.add_edge("validate", END)
    
    return workflow.compile()

# ================== 主函数（示例运行）==================
def main():
    # 准备示例 Git 仓库（若不存在则创建一个模拟）
    if not os.path.exists(REPO_PATH):
        os.makedirs(REPO_PATH, exist_ok=True)
        repo = git.Repo.init(REPO_PATH)
        # 写入初始 openapi.yaml
        init_spec = {
            "openapi": "3.0.0",
            "paths": {
                "/users": {
                    "get": {
                        "summary": "List users",
                        "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}]
                    }
                }
            }
        }
        spec_file = os.path.join(REPO_PATH, API_SPEC_PATH)
        with open(spec_file, 'w') as f:
            yaml.dump(init_spec, f)
        repo.index.add([API_SPEC_PATH])
        repo.index.commit("Initial spec")
        
        # 模拟变更：删除 limit 参数，增加一个新 endpoint
        new_spec = {
            "openapi": "3.0.0",
            "paths": {
                "/users": {
                    "get": {
                        "summary": "List users",
                        "parameters": []   # 删除了 limit
                    }
                },
                "/users/{id}": {
                    "get": {
                        "summary": "Get user by id",
                        "parameters": [{"name": "id", "in": "path", "required": True}]
                    }
                }
            }
        }
        with open(spec_file, 'w') as f:
            yaml.dump(new_spec, f)
        repo.index.add([API_SPEC_PATH])
        repo.index.commit("Breaking change: removed limit param and added new endpoint")
    else:
        # 确保仓库有至少两个 commit
        pass
    
    # 运行 Agent
    app = build_graph()
    initial_state = AgentState(
        repo_path=REPO_PATH,
        old_spec={},
        new_spec={},
        changes=[],
        compatibility_report="",
        pr_comment="",
        final_action=""
    )
    final_state = app.invoke(initial_state)
    
    print("\n" + "="*60)
    print("最终 PR 评论：")
    print(final_state["pr_comment"])
    print(f"\nCI 决策: {final_state['final_action'].upper()}")
    print("="*60)

if __name__ == "__main__":
    main()