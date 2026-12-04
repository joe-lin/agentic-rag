"""Agent 工具集：以 callable 形式挂载到 PraisonAI Agent 的 tools 列表。

- agent_tools.rag_summarize：从向量知识库检索并总结，带 trace 记录
- wechat_publisher.publish_wechat_oa：微信公众号排版与发布流水线

新增工具时在本文件导出，并在 agent/praisonai_agent.py 的
build_agent() tools 列表里显式挂载——只 import 不挂载不会产生工具能力。
"""
