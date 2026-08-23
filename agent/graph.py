"""agent/graph.py — 最小 QA 循环骨架

流程（每次用户输入调用一次图，一问一答式）：
  无当前题 → question_node 出题 → END（等用户回答）
  有回答   → evaluate_answer_node 逐点覆盖判定（带证据）
            → 未覆盖且追问未达上限 → probe_node 点名式追问 → END
            → 已覆盖/达上限 → advance_node 推进 → 下一题或结束

运行:
  cd E:\\AgentLearning\\MockPanel
  .venv\\Scripts\\python -m agent.graph

"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.models import CoverageResult
from agent.state import InterviewState

load_dotenv()

# ---------------------------------------------------------------------------
# 模型：提问/追问用生成模型，覆盖度判定用评判模型（跨模型防自我偏好）
# 骨架阶段两者共用；接 MaaS 端点时设置 JUDGE_BASE_URL/JUDGE_API_KEY/JUDGE_MODEL
# ---------------------------------------------------------------------------
GEN_MODEL_NAME = os.getenv("GEN_MODEL", "deepseek-v4-flash")
gen_llm = init_chat_model(
    model=GEN_MODEL_NAME,
    model_provider="deepseek",
    # DeepSeek V4 默认开启思考模式，而思考模式不支持 tool_choice；
    # with_structured_output 默认走 function calling（强制 tool_choice），
    # 故用 extra_body 显式关闭思考模式（自定义参数必须走 extra_body，不能放顶层）
    extra_body={"thinking": {"type": "disabled"}},
)

judge_llm = gen_llm  # TODO: 换成 qwen（MaaS 端点）做跨模型评判
# 例:
# from langchain_openai import ChatOpenAI
# judge_llm = ChatOpenAI(
#     model=os.getenv("JUDGE_MODEL", "qwen3.7-flash"),
#     base_url=os.getenv("JUDGE_BASE_URL"),
#     api_key=os.getenv("JUDGE_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
# )
structured_judge = judge_llm.with_structured_output(CoverageResult)

# ---------------------------------------------------------------------------
# Prompt 与配置
# ---------------------------------------------------------------------------
INTERVIEWER_SYSTEM = (
    "你是资深技术面试官，正在面试候选人。追问必须具体、尖锐，"
    "点名回答中的具体表述；禁止宽泛提问（如'还有吗''为什么'）。"
    "每次只追问一个问题，不要一次堆多个子问题。"
)
JUDGE_SYSTEM = (
    "你是面试评估官，逐点判定回答是否覆盖预期答案要点。"
    "硬性要求：每个判定必须引用回答原文作为证据；"
    "回答含糊、点到为止的，一律从严判定为未覆盖。"
)

MAX_PROBES_DEFAULT = 2  # 每题最多追问次数（防空转）
QUESTIONS_PATH = Path(__file__).resolve().parent.parent / "docs" / "questions.json"


# ---------------------------------------------------------------------------
# 题库加载
# ---------------------------------------------------------------------------
def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """读 docs/questions.json（generateQuestion.py 的产出）→ 图状态用的题库。"""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [
        {
            # generateQuestion.py 的题目文本可能自带"追问：..."，与动态追问机制重叠，
            # 这里拆掉，只保留主问题，追问统一由图生成
            "question": q["question"].split("追问：")[0].rstrip("。"),
            "points": q["points"],
            "max_probes": MAX_PROBES_DEFAULT,
        }
        for q in raw
    ][:1]


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------
def question_node(state: InterviewState) -> dict:
    """出下一题。"""
    idx = state.get("question_index", 0)
    questions = state["questions"]
    if idx >= len(questions):
        return {"phase": "done"}
    q = questions[idx]
    return {
        "current_question": q,
        "probe_count": 0,
        "coverage": None,
        "phase": "qa",
        "messages": [{"role": "assistant", "content": q["question"]}],
    }


def evaluate_answer_node(state: InterviewState) -> dict:
    """判定回答对每个要点的覆盖情况（带原文证据）。"""
    q = state["current_question"]
    answer = state["messages"][-1].content  # 最后一条是候选人的回答
    prompt = f"""题目: {q["question"]}

预期答案要点:
{json.dumps(q["points"], ensure_ascii=False)}

应聘者回答:
{answer}"""
    coverage = structured_judge.invoke([("system", JUDGE_SYSTEM), ("user", prompt)])
    return {"coverage": coverage.model_dump()}


def probe_node(state: InterviewState) -> dict:
    """针对未覆盖要点生成点名式追问。"""
    q = state["current_question"]
    answer = state["messages"][-1].content
    uncovered = [c["point"] for c in state["coverage"]["items"] if not c["covered"]]
    prompt = f"""原题: {q["question"]}

回答未覆盖以下要点:
{json.dumps(uncovered, ensure_ascii=False)}

应聘者回答:
{answer}

请生成 1 个追问，逼出缺失的要点：点名回答中的具体表述，把问题问到具体细节上。"""
    follow_up = gen_llm.invoke([("system", INTERVIEWER_SYSTEM), ("user", prompt)]).content
    return {
        "probe_count": state.get("probe_count", 0) + 1,
        "messages": [{"role": "assistant", "content": follow_up}],
    }


def advance_node(state: InterviewState) -> dict:
    """本题结束，推进到下一题；题目耗尽则进入 done。"""
    idx = state.get("question_index", 0) + 1
    updates = {
        "question_index": idx,
        "current_question": None,
        "probe_count": 0,
        "coverage": None,
    }
    if idx >= len(state["questions"]):
        updates["phase"] = "done"
    return updates


# ---------------------------------------------------------------------------
# 路由（条件边）
# ---------------------------------------------------------------------------
def route_entry(state: InterviewState) -> str:
    """入口路由：无当前题 → 出题；有题且有新回答 → 评估。"""
    if state.get("phase") == "done":
        return END
    if state.get("current_question") is None:
        return "question"
    return "evaluate"


def route_after_evaluate(state: InterviewState) -> str:
    """评估后：有未覆盖点且未达追问上限 → 追问；否则 → 下一题。"""
    q = state["current_question"]
    uncovered = [c for c in state["coverage"]["items"] if not c["covered"]]
    if uncovered and state.get("probe_count", 0) < q.get("max_probes", MAX_PROBES_DEFAULT):
        return "probe"
    return "advance"


def route_after_advance(state: InterviewState) -> str:
    """推进后：题目耗尽 → END；否则回 question 出下一题。"""
    if state.get("phase") == "done":
        return END
    return "question"


# ---------------------------------------------------------------------------
# 图装配
# ---------------------------------------------------------------------------
def build_graph():
    """装配最小 QA 循环图（MemorySaver 可换 SqliteSaver 做持久化）。"""
    g = StateGraph(InterviewState)
    g.add_node("question", question_node)
    g.add_node("evaluate", evaluate_answer_node)
    g.add_node("probe", probe_node)
    g.add_node("advance", advance_node)

    g.add_conditional_edges(START, route_entry, {"question": "question", "evaluate": "evaluate", END: END})
    g.add_edge("question", END)                                   # 出题后等用户回答
    g.add_conditional_edges("evaluate", route_after_evaluate, {"probe": "probe", "advance": "advance"})
    g.add_edge("probe", END)                                      # 追问后等用户回答
    g.add_conditional_edges("advance", route_after_advance, {"question": "question", END: END})

    return g.compile(checkpointer=MemorySaver())  # TODO: 换 SqliteSaver 持久化


# ---------------------------------------------------------------------------
# 骨架阶段的 CLI 驱动（Streamlit 后续替换此函数，图不变）
# ---------------------------------------------------------------------------
def run_cli(questions_path: Path = QUESTIONS_PATH) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    graph = build_graph()
    config = {"configurable": {"thread_id": "mock-session-1"}}
    initial = {
        "questions": load_questions(questions_path),
        "question_index": 0,
        "phase": "intro",
    }
    result = graph.invoke(initial, config)
    shown = 0

    while True:
        ai_texts = [m.content for m in result["messages"] if m.type == "ai"]
        for text in ai_texts[shown:]:
            print(f"\n面试官：{text}")
        shown = len(ai_texts)

        if result.get("phase") == "done":
            print("\n（本轮面试结束——评分与报告在 D11-12 阶段接入）")
            break
        
        print(str(graph.get_state(config=config)))
        user = input("\n你 > ").strip()
        if user.lower() in {"exit", "quit"}:
            print("已退出（会话保存在 checkpointer，可用同一 thread_id 恢复）。")
            break
        result = graph.invoke({"messages": [{"role": "user", "content": user}]}, config)


if __name__ == "__main__":
    run_cli()
