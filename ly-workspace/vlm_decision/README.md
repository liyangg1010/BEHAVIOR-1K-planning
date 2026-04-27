# VLM Decision Model Testing Framework

基于 BEHAVIOR-1K 的 VLM 决策模型测试框架。通过闭环控制，让视觉语言模型（GPT-4o）在仿真环境中执行家庭任务。

## 核心数据流

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Algorithm 1 主循环                            │
│                                                                     │
│  ┌───────────┐    serialize     ┌──────────────────┐                │
│  │ SceneGraph │ ──────────────→ │ 结构化文本 (G_t)  │                │
│  │ Builder    │   (NetworkX →   └────────┬─────────┘                │
│  └───────────┘    text)                  │                          │
│        ↑                                 ↓                          │
│  ┌───────────┐              ┌────────────────────────┐              │
│  │ OmniGibson│              │    VLM Client (GPT-4o) │              │
│  │ Env.step()│              │                        │              │
│  │           │              │  输入:                  │              │
│  │  obs,     │              │   - G_t (场景图文本)    │              │
│  │  reward,  │              │   - O_t (RGB图像)      │              │
│  │  done,    │              │   - I   (任务指令)      │              │
│  │  info     │              │   - H_t (动作历史)      │              │
│  └─────┬─────┘              │   - failure_feedback   │              │
│        │                    │                        │              │
│        │                    │  输出:                  │              │
│        │                    │   - JSON {action,      │              │
│        │                    │     target_object,     │              │
│        │                    │     reasoning}         │              │
│        │                    └───────────┬────────────┘              │
│        │                                │                          │
│        │     execute_controller         ↓                          │
│        │    (逐步 env.step)    ┌─────────────────────┐             │
│        ╰─────────────────────  │  Action Executor    │             │
│                                │                     │             │
│                                │  VLM JSON           │             │
│                                │    → primitive enum  │             │
│                                │    → resolve object  │             │
│                                │    → apply_ref()     │             │
│                                │    → generator yield │             │
│                                └──────────┬──────────┘             │
│                                           │                        │
│                              success?     │                        │
│                             ┌─────────────┴──────────┐             │
│                             │ YES                 NO │             │
│                             ↓                     ↓  │             │
│                     ┌──────────────┐   ┌──────────────────┐        │
│                     │ 更新 H_{t+1} │   │ failure_feedback │        │
│                     │ 记录轨迹 τ   │   │ → 注入下一步VLM  │        │
│                     │ 检查BDDL目标 │   │   prompt重新决策 │        │
│                     └──────────────┘   └──────────────────┘        │
│                                                                     │
│  终止条件: BDDL目标满足 ∨ VLM输出"done" ∨ 达到max_steps            │
└─────────────────────────────────────────────────────────────────────┘
```

### 单步数据流明细

```
Step t:
  1. env_wrapper.get_observation()
     └→ scene_graph (nx.DiGraph)  +  rgb_image (H×W×3 uint8)

  2. scene_graph_serializer.serialize(graph, object_scope)
     └→ "=== SCENE STATE ===\nOBJECTS:\n- bowl.n.01_1 ..."

  3. vlm_client.predict_action(sg_text, instruction, history, rgb, ...)
     ├→ prompt_builder 组装 system_prompt + step_prompt + base64图像
     ├→ OpenAI API 调用 (GPT-4o vision)
     └→ VLMResponse { action: "GRASP", target_object: "bowl.n.01_1" }

  4. action_executor.execute(vlm_response)
     ├→ "GRASP" → StarterSemanticActionPrimitiveSet.GRASP
     ├→ "bowl.n.01_1" → object_scope["bowl.n.01_1"].wrapped_obj
     ├→ controller.apply_ref(GRASP, bowl_obj)  # returns generator
     ├→ for action in generator: env.step(action)  # N次物理仿真
     └→ ExecutionResult { success, error_type, sim_steps_taken }

  5. evaluator.check_goal()
     └→ evaluate_goal_conditions() → q_score, done

  6. logger.log_step(...)
     └→ images/step_000.png + vlm_traces/step_000.json
```

## 文件结构

```
ly-workspace/
├── configs/
│   └── default.yaml              # 默认配置
├── vlm_decision/
│   ├── main.py                   # 入口：Algorithm 1 主循环
│   ├── config_schema.py          # 配置数据类
│   ├── env_wrapper.py            # 环境封装（场景图、RGB、目标检查）
│   ├── scene_graph_serializer.py # 场景图 → 结构化文本
│   ├── prompt_builder.py         # VLM Prompt 模板
│   ├── vlm_client.py             # GPT-4o API 调用与解析
│   ├── action_executor.py        # VLM输出 → Primitive Skill 执行
│   ├── evaluator.py              # q_score 评估
│   └── logger.py                 # 轨迹、视频、VLM trace 记录
└── PLAN.md                       # 设计文档
```

## 使用方法

### 基本运行

```bash
cd ly-workspace
python -m vlm_decision.main --config configs/default.yaml
```

### 命令行参数覆盖

```bash
python -m vlm_decision.main --config configs/default.yaml \
  --task washing_bowls \
  --def-id 0 \
  --inst-id 0 \
  --primitive-type starter \
  --max-steps 30
```

### 环境变量

运行前需设置 OpenAI API Key：

```bash
export OPENAI_API_KEY="your-api-key"
```

## 配置说明

`configs/default.yaml` 中的主要配置项：

| 配置项 | 说明 |
|--------|------|
| `og_config_override.task.activity_name` | BEHAVIOR-1K 任务名 |
| `primitives.type` | `starter`（物理执行）或 `symbolic`（符号传送） |
| `vlm.model` | VLM 模型名称（默认 gpt-4o） |
| `execution.max_steps` | 最大 VLM 决策步数 |
| `logging.output_dir` | 输出目录 |

## 输出

每次运行在 `outputs/{task}_{timestamp}/` 下生成：

- `trajectory.json` — 完整轨迹与评估指标
- `metrics.json` — 最终 q_score、成功率等
- `images/` — 每步 RGB 截图
- `vlm_traces/` — 每步 VLM 请求与响应
- `video.mp4` — 执行过程视频

## 终止条件

任务在以下任一条件满足时结束：

1. BDDL 目标谓词全部满足（成功）
2. VLM 输出 `"done"`
3. 达到最大步数
