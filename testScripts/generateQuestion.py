"""
1. 生成题目及追问点清单
2. 为生成题目评分
"""

import os
from dotenv import load_dotenv
import json

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from openai import OpenAI

load_dotenv()

question_prompt = """【角色】
资深招聘面试设计专家。

【任务】
根据岗位 JD 与应聘者简历，生成若干面试题；每题附预期答案要点及示例答案，示例答案要从出题人的角度出发，覆盖所有预期答案要点。

【输入】
- 岗位 JD：<岗位JD原文>
- 应聘者简历：<应聘者简历原文>
- 题目数量：<未指定则默认 5 题>

【出题要求】
1. 紧扣 JD 核心胜任力，并结合简历中的项目经历、业绩成果、职业动机或信息疑点设问；
2. 题意明确、无歧义，优先采用行为式或情景式提问；
3. 追问点分层设计：澄清事实 → 深挖思路与行为 → 验证结果与反思；
4. 预期答案要点客观、可评判，并与考查点对应；
5. 不涉及与岗位无关的隐私或歧视性内容。

【输出内容】
严格输出一个 JSON 对象（不要 markdown 代码块，不要任何解释性文字），格式如下：
{"items": [{"question": "面试题原文", "points": ["预期答案要点1", "预期答案要点2"], "score": 0.0, "sample_answer": "示例答案"}]}
其中 question 为面试题原文，points 为预期答案要点列表，score 为评分（1-5 之间的数字，可留 0 由后续评分环节填写）sample_answer为示例答案。
"""

import re
from typing import List

class Question(BaseModel):
    question: str = Field(description="面试题原文")
    points: list = Field(description="预期答案要点")
    score: float = Field(description="评分")
    sample_answer: str = Field(description="示例答案")
    
class QuestionList(BaseModel):
    items : List[Question]

question_llm = init_chat_model(
    "deepseek-v4-flash",
    model_provider='deepseek',
    extra_body={'thinking': {'type': 'disabled'}}
)
s_llm = question_llm.with_structured_output(QuestionList)

question_agent = create_agent(
    model=question_llm,
    system_prompt=question_prompt,
)


score_llm = OpenAI(
    base_url='https://llm-qtylrrludm8pars3.cn-beijing.maas.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY')
)


questions_text = question_agent.invoke({'messages': [('user', '请你生成2道LangChain相关的,2道RAG相关的、2道大模型基础的面试题目')]})['messages'][-1].content
print(questions_text)

# from langchain.messages import SystemMessage, HumanMessage
# questions_text = s_llm.invoke([SystemMessage(question_prompt),HumanMessage('请你生成2道LangChain相关的,2道RAG相关的、2道大模型基础的面试题目')]).model_construct()
# print(questions_text)

def parse_json(text: str):
    """去除可能的 markdown 代码块包裹后解析 JSON。"""
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text)
    return json.loads(text)


parsed = parse_json(questions_text)
# 兼容两种输出：{"items": [...]} 或直接是 [...]
if isinstance(parsed, dict) and 'items' in parsed:
    questions = QuestionList.model_validate(parsed).items
else:
    questions = QuestionList.model_validate({'items': parsed}).items

for q in questions:
    score_text = score_llm.chat.completions.create(
        model='qwen3.7-flash',
        messages=[{"role":"system", "content": """
【角色】 资深面试题评审专家。

【任务】 根据给定的面试题及预期答案要点，对面试题质量进行评分。

【输入】

面试题：{{question}}
预期答案要点：{{points}}
目标岗位/级别（可选）：{{岗位与级别}}
【评分标准】 按 1–5 分评分，5 分为最高，从以下维度评估：

题意清晰度：表述无歧义、要求明确；
考点覆盖度：题目与预期答案要点一致，能有效考查目标知识与能力；
难度匹配度：难度与目标岗位/级别匹配，区分度合理；
可回答性：信息充分，候选人可基于题干独立作答；
公平性：无误导性信息，不依赖无关背景。

最后生成综合平均分。
【约束】

仅依据给定材料评分，不引入额外假设；
评分客观，依据可核查；
不评价出题人。
【输出格式】
仅输出分数，如：4.5
"""}, {"role": "user", "content":str(q)}]
    ).choices[0].message.content
    q.score = float(score_text)


with open('./docs/questions.json', "w", encoding='utf-8') as f:
    json.dump([q.model_dump() for q in questions], f, indent=4, ensure_ascii=False)