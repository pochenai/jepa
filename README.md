# jepa — 用启发式策略在纯 RGB 上解决 JEPA 机械臂基准

> 一个**零依赖、零神经网络、零示教数据**的纯 Rust 策略，只读 240×320 RGB 帧，通过解析 IK + 颜色分割 + 固定编排完成 5 个双臂操作任务；Python + MuJoCo 负责独立评测与审计。v35 在 dev 上 99.8%、standard 99.3%、perturbed 98.3%，审计单测 5/5 通过。实现为 struct/method 结构化 Rust，与紧凑基线**逐局行为一致**（3000/3000 局成功标记零差异）。

## 解决什么问题

JEPA 基准要求策略在**只有像素输入**（没有关节角、没有物体位姿、没有状态特权信息）的情况下，驱动两台 6-DOF 机械臂 + 夹爪完成 5 个接触丰富的操作任务，并在**未见过的随机初始布局**和**加宽扰动**下保持高成功率。难点不是"更快"，而是"没有它做不到"的那件事：

- 不能查状态 → 必须从 RGB **重建**物体位姿；
- 不能学习 → 必须用**可解释的启发式**（几何 + 编排）而非训练权重；
- 要泛化 → 扰动会加宽初始位姿、光照、质量、摩擦，策略不能依赖特定数值。

参考实现：[brian-muen/2265](https://github.com/brian-muen/2265)、[HaochenZhao/myjepa](https://github.com/HaochenZhao/myjepa)、[ziangit/5kb-robot](https://github.com/ziangit/5kb-robot)、[CoreSheep/code-to-jepa-without-nn](https://github.com/CoreSheep/code-to-jepa-without-nn)。

## 方案定义（一句话）

**像素 → 中值归一化颜色分割 → 平面投影重建世界 XY → 解析平面 5-DOF IK → PCA 朝向估计 → 每任务固定编排（jepa 带视觉伺服重试）**，全程无学习、无外部 crate。

```
 RGB 帧 (240x320x3)
   │  md()  逐通道中值归一化（抗光照抖动）
   ▼
 颜色分类 ci() / 阈值扫描 sc()
   │  pr()  针孔反投影到指定高度平面 → 世界 XY 点云
   ▼
 质心 mn() + PCA 朝向 mo()（solid-blob 主轴）
   │  ik()  平面 5-DOF 解析逆解（臂基座固定）
   ▼
 关节目标 [F;14] ──act() 平滑插值──► MuJoCo step
   └─ hv() 腕相机 FK 投影，用于视觉伺服重定位
```

## 五个任务

| 任务 | 目标 | 成功判据（独立评分） |
|---|---|---|
| `jepa` | 把 J/E/P/A 四个字母块摆到指定槽位 | 位置误差 <5 mm，朝向 <5°，曾 lifted >50 mm |
| `jepa_perturbation` | 同上，但执行中脚本手会**两次**挪走块 | 同上 + 恰好响应 2 次位移 |
| `cube_turn` | 双臂协作把魔方翻转 90° | turn=90±5°、双臂同时持握、XY 漂移 <10 mm |
| `marker_insertion` | 把黑/红两支笔插入笔筒 | 相对筒心 <26 mm、z∈(64,74)、竖直 |
| `airpods_insertion` | 耳机 + 配对件入座并合盖 | 相对 case <2.5 mm、入座高度、盖角 <5° |

## 结果（v35，结构化纯 Rust；与紧凑基线逐局一致）

每 split 5 任务 × 200 = 1000 局；`lb95` 为 Clopper–Pearson 单侧 95% 下界。

| 任务 | dev | standard | perturbed |
|---|---|---|---|
| airpods_insertion | 200/200 | 200/200 | 198/200 |
| cube_turn | 199/200 | 199/200 | 195/200 |
| jepa | 200/200 | 200/200 | 200/200 |
| jepa_perturbation | 200/200 | 199/200 | 194/200 |
| marker_insertion | 199/200 | 195/200 | 196/200 |
| **总体** | **99.8%** | **99.3%** | **98.3%** |

审计单测 `benchmark.test_benchmark` **5/5 通过**：源码约束审计、隔离子进程回放 SHA-256 一致性、黑屏/静止/陈旧帧负对照、相机与 step 边界、数据划分与统计下界。

**已知局限**：perturbed 加宽了初始位姿/光照/质量/摩擦，`marker`（黑笔落姿）、`jepa_perturbation`（放置精度 5–7 mm）、`cube_turn`（漂移尾段）、`airpods`（耳机入座姿态）尚未全部达到 99.5% 目标，将在结构化重构后的增强阶段集中修复。

## 约束与 FFI 协议

- **纯 Rust，零外部 crate**（`Cargo.toml` 的 `[dependencies]` 为空）；禁用 `std::fs/env/net/process`、`include_bytes!/include_str!`。
- **纯 RGB 输入**：跨 FFI 只有 230400 字节帧进、相机索引/14-DOF 关节向量/done 出。
- C ABI：`policy_new() -> *Policy`、`policy_step(p, rgb, out) -> i32`、`policy_free(p)`。
  - 返回 `0/1/2`：请求 head/wrist0/wrist1 相机帧（下一轮传入 `rgb`）；
  - 返回 `3`：`out[14]` 为关节目标，执行一步仿真；
  - 返回 `4`：结束。
- 策略在独立线程运行，通过同步通道与 FFI 交换帧/动作，保证回放确定性。

## 运行

```bash
cargo build --release                                  # 编译策略 .so
.venv/bin/python -m benchmark.generate                 # 生成 dev/standard/perturbed（固定主种子）
.venv/bin/python -m benchmark.evaluate --split dev --jobs 14 --out reports/dev.json
.venv/bin/python -m benchmark.evaluate --split standard --jobs 14 --out reports/standard.json
.venv/bin/python -m benchmark.evaluate --split perturbed --jobs 14 --out reports/perturbed.json
.venv/bin/python -m unittest benchmark.test_benchmark -v   # 审计
.venv/bin/python record_videos.py                      # 录制 5 任务视频到 media/
```

评测依赖：`mujoco`、`numpy`（视频另需 `imageio-ffmpeg`、`pillow`）。

## 目录

```
src/lib.rs            纯 Rust 策略（struct/method 结构化实现：视觉/运动学原语 + Controller + C ABI）
benchmark/            Python 评测 harness：scene/rig/glyphs/generate/evaluate/rust_bridge/test_benchmark
reports/              dev/standard/perturbed 评测报告（含逐局结果与代码/输入 SHA-256）
media/                5 任务演示视频
record_videos.py      视频录制（独立高分辨率渲染，不扰动策略输入）
```
