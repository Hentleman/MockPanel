
from openai import OpenAI
import os

def improve_prompt(prompt: str) -> str:
    client = OpenAI(api_key = os.getenv('DEEPSEEK_API_KEY'), base_url='https://api.deepseek.com')

    for _ in range(3):
        resp = client.responses.create(
                model='deepseek-v4-flash',
                input=f'''你是一名资深提示词工程师。请优化下面的提示词，遵循「简洁、精炼」原则：剔除冗余与情绪化表述，提炼出角色、任务、约束、输出格式四大要素，确保语义精准、边界明确、信噪比高；必要时可联网搜索扩充背景知识。
待优化提示词：`{prompt}`

硬性要求：
1. 仅输出优化后的提示词，不输出任何解释、前缀或评论；
2. 完整保留原意，不遗漏关键指令与必要信息；
3. 表达精炼，结构清晰，可直接复制使用。''',
                tools=[{'type': 'web_search'}],
            )
        prompt = resp.output_text
        
    print('-------Final Prompt--------')
    print(prompt)
    
if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv()
    print(improve_prompt('你是一个专业的简历编写者，擅长优化简历。'))