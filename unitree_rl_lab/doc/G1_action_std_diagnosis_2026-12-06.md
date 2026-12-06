# G1 动作 std 诊断与改进（2026-12-06）

已经为 `Unitree-G1-29dof-Velocity` 接入较低的熵奖励和每个 PPO minibatch 更新后的 std 范围限制。根据用户后续调整，熵系数现为 0.005，恢复旧模型时不再执行一次性 0.7 倍缩放（`resume_action_std_scale=1.0`）。初始 std=0.5、std 范围 [0.05, 0.5] 保留。尚未进行足够长的训练和完整困难地形评估，不能据此宣称地形成功率已经提升。

## 实际观察

| 训练目录 | 起始平均 std | 中间/末尾平均 std |
| --- | ---: | ---: |
| `2026-12-02_13-53-07` | 0.4187（103900） | 0.6906（106708） |
| `2026-12-02_15-41-42` | 0.6895（106700） | 0.7237（108366），0.7150（110031） |
| `2026-12-05_09-55-58_soft` | 0.4927（108100） | 0.4689（109140） |

括号内是训练迭代号。这些目录存在分叉续训，不应当作单条连续训练曲线。历史上确实有 std 明显增长，但最近一段并未持续暴涨。

本次读取的旧 checkpoint：

`/home/wangzishuo/My_project/unitree_rl_lab/logs/rsl_rl/unitree_g1_29dof_velocity/2026-12-05_09-55-58_soft/model_109100.pt`

其 std 最小/平均/最大为 **0.08695 / 0.46870 / 0.65263**。动作配置为 `q_target = q_default + 0.25 * action`，控制周期 0.02 秒；所以各维度平均位置目标噪声标准差约为 `0.25 × 0.46870 = 0.11718 rad`，约 6.71°。这是目标角度噪声，不等于实际关节位置摆幅或机身 yaw 误差。

已有工作区报告 `/home/wangzishuo/My_project/G1_台阶成功率卡点测试表_2026-12-06.md` 使用另一份模型，记录了 18 个采样动作回合成功 0 次、18 个均值动作回合成功 9 次；到达平台后，总角速度达标比例分别为 6.2% 和 82.9%。它支持“采样会明显干扰稳定站立”，但样本量小、初始状态没有严格配对，而且均值动作仍有一半未成功，不能把全部困难地形瓶颈归因于 std。

## std 为什么会上升

1. 本机 RSL-RL 的 `ActorCritic` 直接把每个动作维度的 `std` 声明为可学习参数；所有状态共用这一组参数。它不是随训练自动下降的预设噪声。
2. PPO 的损失包含 `-entropy_coef * entropy.mean()`。当前高斯分布的熵为 `sum(log(std_i)) + 常数`，所以该项对直接参数化 std 的梯度是 `-entropy_coef / std_i`。最小化损失时，这部分梯度持续推动 std 增大；策略损失同时也会影响 std，二者竞争。
3. 原 G1 配置一直使用 `entropy_coef=0.01`，没有 std 上下界，也没有随训练阶段减弱熵奖励的机制。PPO 的概率比率裁剪和 KL 自适应学习率不等于 std 的绝对上限。
4. 恢复训练会加载 checkpoint 的 std 和 Adam 状态；只修改 `init_noise_std` 无法改变已经保存的 std。原有一次性降噪辅助函数此前没有被训练 runner 调用。

这些是源码中可以直接确认的机制。历史 TensorBoard 没有分别记录策略项和熵项对 std 的梯度，因此无法从现有日志精确量化那次增长中两者各自的贡献，也不能宣称熵奖励是唯一原因。

本地依据：

- `/home/wangzishuo/My_project/env_isaaclab/lib/python3.11/site-packages/rsl_rl/modules/actor_critic.py`：std 参数、Normal 分布和熵。
- `/home/wangzishuo/My_project/env_isaaclab/lib/python3.11/site-packages/rsl_rl/algorithms/ppo.py`：总损失和 optimizer 更新。
- `/home/wangzishuo/My_project/env_isaaclab/lib/python3.11/site-packages/rsl_rl/runners/on_policy_runner.py`：模型和优化器的恢复。

## 已实施的修改

| 设置 | 原 G1 默认 | 新 G1 默认 |
| --- | ---: | ---: |
| 初始 std | 1.0 | 0.5 |
| 熵系数 | 0.01 | 0.005 |
| std 范围 | 无 | [0.05, 0.5] |
| 从未降噪的旧模型恢复 | 原样加载 | 保留恢复值，不额外缩放；仍受 std 范围约束 |

配置位于：

`/home/wangzishuo/My_project/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py`

新增的 `G1PPORunnerCfg` 仅由 G1 29dof 任务选择；H1 和 mimic 的配置保持原值。上下界是当前保守的调参起点，并非通过地形成功率搜索得出的最优值。

实现位于：

- `/home/wangzishuo/My_project/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/utils/action_noise.py`
- `/home/wangzishuo/My_project/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/utils/rsl_rl_runner.py`

恢复旧模型时，默认不额外缩放 std，也不因缩放而清除其 Adam 状态。加载值超出 [0.05, 0.5] 时，仍执行保留的边界约束，并清除越界坐标的动量。旧的一次性缩放辅助函数保留为可选能力；当前 G1 配置 `resume_action_std_scale=1.0`，关闭该能力。

每次优化器更新后，投影实际的 std 参数；只清除越过边界坐标的优化器动量。支持 scalar std 和 log std。采样和 PPO 概率计算使用同一个参数化分布，没有裁剪采样后的动作。高斯分布仍有尾部，std 上限不是单次动作偏差的硬上限。

新增 TensorBoard 指标：

- `Policy/current_mean_noise_std`
- `Policy/min_noise_std`、`Policy/max_noise_std`
- `Policy/noise_std/action_00` 至 `action_28`（按策略动作维度顺序）
- `Policy/entropy_coef`

## z 误差与课程

当前普通地形课程晋级使用 XY 速度误差和绕 z 轴的 yaw 角速度误差。`error_vel_yaw` 并不是竖直速度误差；竖直速度和机身高度另有奖励项。G1 当前晋级配置的 yaw 误差下限门槛为 0.35 rad/s。

降低 std 有望改善采样引起的转动扰动，但这次没有改奖励权重或晋级门槛，也没有解决工作区未接入的台阶专项代码。

## 当前调整的验证

动作噪声相关 12 项测试全部通过，新增验证了关闭缩放时，std 及其优化器状态保持原值（在边界范围内）；配置测试确认熵系数为 0.005、恢复缩放系数为 1.0。

## 历史验证（使用调整前的 0.001 熵系数和 0.7 倍缩放）

以下记录保留为历史，不能视为当前 0.005 / 不缩放配置的仿真结果。

1. 动作噪声相关 10 项测试全部通过，覆盖 scalar/log std、连续增熵更新和低端边界、只修改 std 相关优化器状态、旧模型首次恢复、重复恢复、从头训练标记和 G1 配置隔离。
2. 完整测试集 98 项中 95 项通过，1 项失败、2 项错误。三个问题都来自已有的 `test_stair_specialization.py`：普通/台阶环境筛选接口缺失、推扰未排除台阶环境，以及混合回合奖励归一化不匹配。在临时副本中将本次修改的已跟踪源码还原为 HEAD 后，三个问题仍完全复现。
3. Isaac Sim 实测 32 个环境、每次 2 轮完整 PPO 更新：

| 检查点 | 最小 std | 平均 std | 最大 std |
| --- | ---: | ---: | ---: |
| 原模型 | 0.086945 | 0.468702 | 0.652630 |
| 首次恢复，加载后 | 0.060862 | 0.328092 | 0.456841 |
| 首次恢复，训练 2 轮后 | 0.060886 | 0.328131 | 0.456612 |
| 再次恢复，训练 2 轮后 | 0.060987 | 0.328109 | 0.456466 |

第二次恢复保留第一次的降噪标记，没有再次缩小。首次验证的环境数为 32，旧模型为 256，因此该次地形分配无法原样恢复，采用配置的初始分配；这两次运行只验证加载和训练流程，不用于评估课程晋级或成功率。

完整日志、测试结果、验证 checkpoint 和 `summary.json` 保存于：

`/home/wangzishuo/My_project/unitree_rl_lab/outputs/std_control_validation_20261206`

验证运行已移出正式训练目录，原 checkpoint 未被覆盖。

## 继续训练

建议先从本次检查的旧模型续训 1000 轮，保留原来的 256 个环境：

```bash
cd /home/wangzishuo/My_project/unitree_rl_lab
/home/wangzishuo/My_project/env_isaaclab/bin/python scripts/rsl_rl/train.py \
  --headless --task Unitree-G1-29dof-Velocity \
  --num_envs 256 --max_iterations 1000 \
  --resume --load_run 2026-12-05_09-55-58_soft \
  --checkpoint 'model_109100[.]pt$' \
  --run_name std_control
```

新设置会自动生效。默认恢复原 std，不额外乘 0.7；超出范围的值仍按 [0.05, 0.5] 约束。新任务实际使用的参数可在对应 `params/agent.yaml` 核对。

评估时同时看 yaw 跟踪误差、地形等级、回合长度/跌倒率和双脚平台承重情况，并使用一致的初始状态与指令，比较当前范围约束下的采样动作和均值动作。std 变小本身不代表策略性能已经提升。
