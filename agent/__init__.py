"""Agent 层：基于 PraisonAI 的产品专家 Agent。

- praisonai_agent.py：Agent 构造、单次评测入口 run()、交互式多轮 chat_loop()
- tools/：Agent 可调用的 callable 工具（RAG 检索、联网搜索、公众号发布）

本包同时作为评测入口：eval/runner.py 按路径加载 praisonai_agent.py，
调用 run(question) 获取答案与完整调用链 trace。
"""
