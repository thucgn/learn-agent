# learn-agent

一个用于学习 Agent 框架构建方式的 Python 项目。

这个仓库不追求“大而全”的 Agent 平台能力，而是通过一个尽量小的实现，帮助你理解几个核心问题：

- LLM 如何被封装成可调用的推理模块
- 工具如何注册、发现和执行
- ReAct Agent 如何基于 `Thought / Action / Observation` 循环工作
- 一个最小 Agent 项目应该如何组织代码、测试和配置

## 项目定位

`learn-agent` 适合以下场景：

- 想从零开始理解 Agent 框架的基本组成
- 想学习工具调用（Tool Calling）的最小实现
- 想阅读一个规模较小、便于修改和实验的示例项目
- 想在此基础上继续扩展更多工具、记忆、规划或多 Agent 能力

如果你的目标是直接用于生产环境，这个项目目前还比较早期，更适合作为学习和实验代码。

## 当前能力

项目目前包含以下核心模块：

- `AgentsLLM`：封装大模型客户端，负责发送消息并接收流式输出
- `ToolExecutor`：负责工具注册、内置工具加载和工具查找
- `Search` 工具：基于 `serpapi` 的简单搜索工具
- `ReActAgent`：根据提示词输出 `Thought` 与 `Action`，再执行工具并记录观察结果
- `PlanAndSolveAgent`：先生成分步计划，再由执行器逐步调用 LLM 完成计划
- `perf`：提供简单的耗时统计装饰器和上下文管理器

## 项目结构

```text
learn-agent/
├── learn_agent/
│   ├── __init__.py
│   ├── agents_llm.py      # 大模型调用封装
│   ├── log_config.py      # 日志配置
│   ├── perf.py            # 性能统计工具
│   ├── plan_and_solve_agent.py # Plan-and-Solve Agent 实现
│   ├── react_agent.py     # ReAct Agent 实现
│   ├── tool_executor.py   # 工具注册与执行器
│   └── tools.py           # 内置工具（当前为 Search）
├── tests/
│   ├── conftest.py
│   ├── test_main.py
│   ├── test_plan_and_solve_agent.py
│   ├── test_reactagent.py
│   └── test_tool.py
├── pyproject.toml
└── README.md
```

## 工作原理

### ReAct Agent

`ReActAgent` 的大致执行流程如下：

1. `ReActAgent` 根据用户问题构造提示词
2. `AgentsLLM` 调用大模型生成响应
3. Agent 从模型输出中解析出：
   - `Thought`
   - `Action`
4. 如果 `Action` 是工具调用，例如 `Search[关键词]`，则交给 `ToolExecutor`
5. 工具执行后返回 `Observation`
6. `Observation` 会追加到历史上下文中，进入下一轮推理
7. 当模型输出 `Finish[最终答案]` 时结束流程

这是一种非常适合学习 Agent 基础机制的最小闭环。

### Plan-and-Solve Agent

`PlanAndSolveAgent` 使用“先规划、后执行”的流程：

1. `Planner` 请求 LLM 将问题拆分成多个子任务
2. LLM 按约定返回包裹在 `python` 代码块中的字符串列表
3. `Planner` 解析这个列表作为执行计划
4. `Executor` 按顺序为每个子任务请求一次 LLM
5. 每一步的任务和结果会累积到历史记录，供后续步骤参考
6. 所有步骤完成后打印最终一步的结果

该实现只负责规划和逐步调用 LLM，不负责工具调用；它与 `ReActAgent` 代表两种不同的 Agent 任务分解方式。

## 环境要求

- Python `3.10+`
- 一个可用的兼容 OpenAI SDK 的模型服务
- `SerpAPI` Key（如果你要使用搜索工具）

## 安装

```bash
git clone <your-repo-url>
cd learn-agent
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

如果你只想快速安装依赖，也可以使用：

```bash
pip install -U pip
pip install -e .
```

## 环境变量配置

项目通过 `.env` 加载配置。你至少需要准备以下变量：

```bash
LLM_API_KEY=your_api_key
LLM_MODEL_ID=your_model_name
LLM_BASE_URL=your_base_url
LLM_TIMEOUT=30
SERPAPI_API_KEY=your_serpapi_key
```

说明：

- `LLM_API_KEY`：模型服务 API Key
- `LLM_MODEL_ID`：模型名称
- `LLM_BASE_URL`：兼容 OpenAI 接口的服务地址
- `LLM_TIMEOUT`：请求超时时间，单位秒
- `SERPAPI_API_KEY`：搜索工具使用的 SerpAPI Key

建议你在仓库根目录自行创建 `.env` 文件。

## 快速开始

### 1. 测试工具注册与调用

可以先阅读或运行测试中的示例逻辑，理解工具系统的最小使用方式。

核心流程是：

- 创建 `ToolExecutor`
- 注册 `Search` 工具
- 通过工具名获取工具函数
- 执行工具并拿到返回结果

### 2. 直接调用 LLM 封装

`learn_agent/agents_llm.py` 提供了一个简单的独立示例入口：

```bash
python -m learn_agent.agents_llm
```

这会向模型发送一个示例问题，并打印流式输出内容。

### 3. 在代码中运行 ReAct Agent

你可以参考下面的最小示例：

```python
from learn_agent.agents_llm import AgentsLLM
from learn_agent.react_agent import ReActAgent
from learn_agent.tool_executor import ToolExecutor

import learn_agent.tools  # 确保内置工具完成注册


tool_executor = ToolExecutor()
tool_executor.registerBuiltinTools()

llm_client = AgentsLLM()
agent = ReActAgent(llm_client, tool_executor, max_steps=5)

result = agent.run("Nvidia 最新的GPU型号是什么")
print(result)
```

### 4. 在代码中运行 Plan-and-Solve Agent

```python
from learn_agent.agents_llm import AgentsLLM
from learn_agent.plan_and_solve_agent import PlanAndSolveAgent


agent = PlanAndSolveAgent(AgentsLLM())
agent.run("一个水果店周一卖出15个苹果，周二卖出数量是两倍，周三比周二少5个，三天共卖出多少个？")
```

`run()` 当前会将规划过程、各步骤结果和最终答案打印到终端，不返回最终答案。

## 运行测试

```bash
pytest -q
```

说明：

- 与 LLM 或外部搜索相关的测试依赖环境变量和外部服务
- 如果本地没有配置相应 Key，部分测试行为会受到限制
- 这个仓库当前的测试更偏向示例验证，而不是严格隔离的单元测试

## 适合二次扩展的方向

如果你想继续把它做成更完整的 Agent 学习项目，可以考虑按下面方向演进：

- 增加更多内置工具，例如文件读写、网页抓取、代码执行
- 为 `ReActAgent` 增加更稳定的输出解析与异常恢复
- 为 `PlanAndSolveAgent` 增加空计划处理、结构化计划和最终结果返回
- 引入 Memory 机制，支持长期/短期上下文
- 把提示词模板拆分为可配置模块
- 为工具系统增加参数校验和工具元数据
- 补充 mock 测试，降低对外部 API 的依赖
- 增加 CLI 或 Web Demo，方便演示 Agent 运行过程

## 已知限制

当前版本是学习型实现，存在一些刻意保留的简化点：

- 代码风格与命名还偏实验性质
- Agent 输出解析依赖固定文本格式，鲁棒性有限
- `PlanAndSolveAgent` 依赖 LLM 返回特定的 Python 列表格式，且当前每个步骤都独立发起一次请求
- 工具协议较简单，缺少结构化参数定义
- 外部依赖较强，尤其是模型服务和搜索接口
- 测试覆盖和错误处理仍有提升空间

这些限制并不影响它作为学习项目的价值，反而能帮助你更容易看清一个 Agent 框架的核心骨架。

## 为什么值得读这个项目

很多 Agent 框架功能很强，但对初学者不够透明。这个项目的价值在于：

- 模块少，容易读完
- 依赖关系直观，容易定位入口
- ReAct 循环清晰，便于调试
- 非常适合自己动手加功能、改实现、做实验

如果你正在学习 Agent，这类“小而完整”的仓库往往比直接阅读大型框架更有效。

## 开发建议

建议按下面顺序阅读源码：

1. `learn_agent/tool_executor.py`
2. `learn_agent/tools.py`
3. `learn_agent/agents_llm.py`
4. `learn_agent/react_agent.py`
5. `learn_agent/plan_and_solve_agent.py`
6. `tests/`

这样能先理解“工具怎么工作”，再理解“Agent 怎么调工具”。

## License

如果你准备公开发布，建议补充一个明确的开源许可证，例如 `MIT`。

当前仓库中尚未看到单独的 License 文件，如需我补上，也可以一起处理。
