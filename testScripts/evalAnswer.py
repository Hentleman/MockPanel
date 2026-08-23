"""
为回答评分
"""

import os
from dotenv import load_dotenv
import json

from langchain.agents import create_agent
from pydantic import BaseModel, Field
from openai import OpenAI

load_dotenv()

question_agent = create_agent(
    "deepseek:deepseek-v4-flash",
    system_prompt="""
    【角色】 面试考官。

【任务】 根据面试题及其追问点清单：
    {
        "question": "请解释LangChain中的Chain是什么？并举例说明如何通过LangChain实现一个包含提示模板、模型调用和输出解析的简单链。追问：如果需要在链中增加一个前置数据处理步骤，你如何修改？",
        "points": [
            "Chain是LangChain中串联多个组件以完成特定任务的核心抽象，包括LLM调用、工具调用、数据转换等。",
            "能说出基于Runnable接口的链式调用，如prompt | llm | output_parser。",
            "能举例说明PromptTemplate、ChatOpenAI、StrOutputParser等组件的用法。",
            "对于增加步骤，能使用RunnableLambda或链式组装实现自定义预处理。",
            "能解释链的惰性执行和流式支持等特性。"
        ],
    }，对应聘者回答按 0–100 分打分。

【输入】

应聘者回答：{{应聘者回答原文}}
【评分标准】

参考分数：

100 分：完整命中预期要点，准确且有深度，逻辑清晰；
80 分：命中多数要点，基本准确，少量遗漏或瑕疵；
60 分：命中部分要点，存在明显遗漏或偏差；
40 分：仅少量命中，理解偏差较大；
20 分：基本未命中、答非所问或未有效作答。

【约束】

仅依据给定材料评分，不引入额外信息； 
输出分数及评估证据，如：{"score": 78.5, "evidence": "引用回答原文"}。"""
)

questions_text = question_agent.invoke({'messages': [('user', '''Chain是LangChain中串联多个组件以完成特定任务的核心抽象，这些组件包括LLM调用、工具调用、数据转换等。现代LangChain基于Runnable接口，使用管道操作符（竖线）将各个组件依次连接，形成类似于“提示模板、模型调用、输出解析器”的流水线，数据按顺序经过每个环节。

以具体任务为例，你可以先创建一个提示模板，用于将用户的自然语言问题格式化为模型可接受的指令；然后配置一个ChatOpenAI模型实例，负责根据提示生成原始回答；最后接一个字符串输出解析器，将模型的原始输出提取为纯文本。这三个组件通过管道依次串联，就构成了一条简单的链，当传入输入变量时，链会自动执行模板填充、模型推理和结果解析，最终返回所需答案。

如果需要在链中增加一个前置数据处理步骤，通常的做法是在提示模板之前插入一个自定义处理环节。你可以使用RunnableLambda将任意普通函数包装成可运行组件，或者直接使用链式组装方法，将新的处理函数与原有链首尾相连。这个前置步骤可以对输入数据进行清洗、格式转换、补充上下文或提取关键信息，处理后的结果再传递给后续的提示模板。通过这种方式，你可以在不改变原有链结构的前提下灵活地扩展功能，而且整个链仍然保持清晰的线性流程，易于维护和调试。''')]})['messages'][-1].content
print('--1--')
print(questions_text)

questions_text = question_agent.invoke({'messages': [('user', '''Chain就是一个按顺序执行的工作流，比如 prompt | llm | OutputParser，可以通过使用PromptTemplate模板实现前置处理''')]})['messages'][-1].content
print('--2--')
print(questions_text)

questions_text = question_agent.invoke({'messages': [('user', '''我不会''')]})['messages'][-1].content
print('--3--')
print(questions_text)

