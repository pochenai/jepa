# jepa — 用启发式策略在纯 RGB 上解决双臂操作基准

[English](README.md)

> 一个**零依赖、零神经网络、零示教数据**的纯 Rust 策略，只读 240×320 RGB 帧，通过解析 IK + 颜色
> 分割 + 每任务固定编排（带闭环视觉验证）完成 5 个接触丰富的双臂操作任务；Python + MuJoCo 负责独立
> 评测与审计。当前版本：**dev 100% / standard 100% / perturbed 99.6%**（每任务 200 局），审计单测
> **5/5** 通过。

## 解决什么问题

JEPA 基准要求策略在**只有像素输入**（没有关节角、没有物体位姿、没有状态特权信息）的情况下，驱动两
台 6-DOF 机械臂 + 夹爪完成 5 个接触丰富的操作任务，并在**未见过的随机初始布局**和**加宽扰动**下保持
高成功率。难点不是"更快"，而是"没有它做不到"的那件事：

- 不能查状态 → 必须从 RGB **重建**物体位姿；
- 不能学习 → 必须用**可解释的启发式**（几何 + 编排）而非训练权重；
- 要泛化 → 扰动会加宽初始位姿、光照、质量、摩擦，策略不能依赖特定数值。

参考实现：[brian-muen/2265](https://github.com/brian-muen/2265)、
[HaochenZhao/myjepa](https://github.com/HaochenZhao/myjepa)、
[ziangit/5kb-robot](https://github.com/ziangit/5kb-robot)、
[CoreSheep/code-to-jepa-without-nn](https://github.com/CoreSheep/code-to-jepa-without-nn)。

## 方案定义（一句话）

**像素 → 中值归一化颜色分割 → 平面投影重建世界 XY → 解析平面 5-DOF IK → PCA 朝向估计 → 每任务固定
编排（带闭环视觉验证）**，全程无学习、无外部 crate。

```
 RGB 帧 (240x320x3)
   │  median_normalize()  逐通道中值归一化（抗光照抖动）
   ▼
 颜色分类 / 阈值扫描
   │  project_to_plane()  针孔反投影到指定高度平面 → 世界 XY 点云
   ▼
 质心 + PCA 朝向（solid-blob 主轴）
   │  planar_ik()  平面 5-DOF 解析逆解（臂基座固定）
   ▼
 关节目标 [f64;14] ──平滑插值──► MuJoCo step
   └─ 腕相机 FK 投影，用于视觉伺服重定位 / 验证
```

## 五个任务

| 任务 | 目标 | 成功判据（独立评分） |
|---|---|---|
| `jepa` | 把 J/E/P/A 四个字母块摆到指定槽位 | 位置误差 <5 mm，朝向 <5°，曾 lifted >50 mm |
| `jepa_perturbation` | 同上，但执行中脚本手会**两次**挪走块 | 同上 + 恰好响应 2 次位移 |
| `cube_turn` | 双臂协作把魔方翻转 90° | turn=90±5°、双臂同时持握、XY 漂移 <10 mm |
| `marker_insertion` | 把黑/红两支笔插入笔筒 | 相对筒心 <26 mm、z∈(64,74)、竖直 |
| `airpods_insertion` | 耳机 + 配对件入座并合盖 | 相对 case <2.5 mm、入座高度、盖角 <5° |

## 结果

### 官方划分（每 split 5 任务 × 200 = 1000 局）

`lb95` 为 Clopper–Pearson 单侧 95% 下界。

| 划分 | 总体 | 说明 |
|---|---|---|
| dev | **100.0%**（1000/1000） | 每任务 200/200 |
| standard | **100.0%**（1000/1000） | 每任务 200/200 |
| perturbed | **99.6%**（996/1000） | airpods 198/200、marker 198/200，其余 200/200 |

### 留出验证（perturbed，每任务 1000 局，主种子 987654321）

| 任务 | 成功 | 成功率 | lb95 |
|---|---|---|---|
| jepa | 1000/1000 | 100.0% | 99.70% |
| jepa_perturbation | 997/1000 | 99.7% | 99.23% |
| marker_insertion | 998/1000 | 99.8% | 99.37% |
| cube_turn | 988/1000 | 98.8% | 98.06% |
| airpods_insertion | 992/1000 | 99.2% | 98.56% |

审计单测 `benchmark.test_benchmark` **5/5 通过**：源码约束审计、隔离子进程回放 SHA-256 一致性、
黑屏/静止/陈旧帧负对照、相机与 step 边界、数据划分与统计下界。

### 本轮闭环改进

最大收益来自把开环编排升级为**感知 → 动作 → 验证 → 重试**：

- **marker（98.3% → 99.8%）**：第二支笔平移过杯时还在摆动，扫倒了已放好的第一支笔。修复：先在抓取
  点竖直提升并停摆，再平移过杯（仅对第二支笔生效）。
- **jepa_perturbation（99.4% → 99.7%）**：头相机约 3 mm、随 yaw 变化的视差偏置会把 5 mm 放置误差
  "看成"合格。修复：先扣除偏置再判置信，边界字母用腕相机复核，腕误差 >3 mm 即重放。

### 单局时长（仿真秒，dev 均值）

| 任务 | 均值 | 最大 |
|---|---|---|
| airpods_insertion | 8.9 s | 9.5 s |
| marker_insertion | 10.7 s | 12.0 s |
| cube_turn | 11.3 s | 17.6 s |
| jepa | 26.3 s | 41.0 s |
| jepa_perturbation | 33.0 s | 49.8 s |

### 已知局限（诚实说明）

- **cube_turn（98.8%）**与 **airpods_insertion（99.2%）**尚未达到 99% lb95 门槛。已定位根因：cube
  主要失败在*右臂抓 face*（lifting 过程中 cube 在左夹爪里滑移）；airpods 失败在 bud 插入前未能完全
  立直（抓取滚转 / 腕部运动学限制）。已确认的修复方向是闭环视觉伺服（blue face / bud 倾角在腕相机里
  可检测），属结构性编排改动，而非调参。
- **jepa / jepa_perturbation 受伺服限制**：固定纯 PD 位置执行器会滞后于移动目标，精确放置需要停摆
  保持。速度前馈能提速，但会改变编排所校准的动力学（除非逐 yaw 重标定否则回归准确率），故未启用。

## 设计笔记：参考对比与踩过的坑

参考是 [HaochenZhao/myjepa](https://github.com/HaochenZhao/myjepa)（已克隆研究）：一个透明的
**自定义工作单元**，4335 字节纯 RGB 启发式策略，留出 **24,980/25,000（99.92%）**（cube 100%、
marker 99.98%、buds 99.98%、jepa 99.90%、push 99.74%）。它遵守挑战的核心约束——极小、**纯 RGB、
无特权状态、无示教、无学习**——并明确声明自己"不是官方基准"。

**它能到 99.9% 而我们目前到不了，主要是接口/物理设计差异，不是启发式的极限。** 参考策略输出
**笛卡尔工具位姿** `(x,y,z,yaw,grip)`×2 臂；由**环境**做 IK、速度前馈、5 子步，且伺服硬得多
（臂大关节 `kp=2400/2600/1700`、`kv=62/68/36`，我们统一 `400/14`——大关节约 6×；`6000/80` 是参考*旧笛卡尔* `scene.py` 基线，**不是**拿到 99.9% 的 RGB rig）。我们的基准则把 **14 关节角**直接送进**纯 PD 位置执行器**
（`ctrl==target`、无前馈、单子步），于是策略必须自己做 IK、并对滞后动力学标定开环编排。
`ctrl==target` 是本仓库自加的审计断言，**不是**挑战要求，可以去掉。

我们踩过的坑，以及参考的设计如何各自绕开：

| 坑（我们的版本） | 参考为何没有 |
|---|---|
| airpods bud 插入前没立直（抓取滚转/腕部运动学限制） | 它**单臂直接插 bud**（向下工具），**不做左右交接**，从根上不引入滚转 |
| cube 右臂抓 face 脱靶（硬编码关节 `ca_`/`cr`） | 编排是**物体相对的笛卡尔位姿**，环境 IK 随实际布局自适应，而非假设固定呈现 |
| 伺服滞后 → 长时间停摆、对动力学敏感 | **速度前馈 + 硬伺服 + 5 子步**，跟踪紧且平滑 |
| 宽扰动下可达性/限位失败 | **`az()` 腕 yaw 分支搜索**（±2π 里选旋转最小、不撞限位的解） |
| jepa 抓取失败 | **`present()` 腕相机抓取验证 + 最多 5 次重试**（我们已借鉴，有效） |

注意这不是同一起跑线：参考更硬的伺服 + 前馈让其环境更好控。合法追平意味着采用同样的环境设计
（前馈、可选更硬伺服、环境侧 IK）**并**把编排重新校准到它，然后重审计、重出报告。

**追平计划：**（1）airpods 去掉交接、单臂直接插；（2）cube/airpods 改物体相对笛卡尔编排（替代硬编码
关节）；（3）环境加速度前馈并重标定；（4）腕 yaw 分支优化提升可达性。

### 刚度假设的实测（以及工作单元差异）

我们复现了参考环境并实测（dev / 留出 perturbed）：

| 配置 | dev airpods | dev cube | dev marker | perturbed 总体 |
|---|---|---|---|---|
| 我们软伺服 (400/14) | 99.2% | 98.8% | 99.8% | **99.5%** |
| 仅硬伺服 (2400/2600/1700…) | 99.5% | 0.5% | 71% | — |
| 硬+前馈 | 100% | 98.5% | 36.5% | — |
| 硬+前馈+5子步 | 100% | 100% | 95→100% | **99.26%** |

刚度**确实**是精度主因（dev airpods/cube 冲到 100%），但我们的编排是对软伺服校准的，裸换硬伺服
在留出 perturbed 上**略降**（99.26% < 99.5%）且**更慢**（子步让每策略步=5×仿真时长）。参考的
99.9% 来自其编排**本就为硬伺服设计**，不是刚度 alone。

**关键工作单元差异**：参考臂基座 **±114 mm, −337 mm**；我们 **±220 mm, −260 mm**。参考臂靠近
中心，arm-0 能直接插 bud（无交接）。我们布局下 arm-0→case **均值 421 mm / 最大 505 mm（55% 超
~415 mm 可达极限）**，故无交接 airpods 在不移动臂的情况下不可行。要追平 99.9% 需**对齐工作单元
（臂基座+硬伺服+子步）并移植参考的笛卡尔无交接编排**——是整体重建，不是调参。

**相机分辨率——我们遵循官方规格，参考反而偏离了它。** 原始 INTACT-Zero 的观测是**三路 320×240
RGB 相机**（头 + 左/右腕）。我们基准喂的正是这个规格：三路相机都渲染 **240×320**（H×W = 320×240
W×H），继承自 [brian-muen/2265](https://github.com/brian-muen/2265)——我们的 `scene.py`/`rig.py`
是它的直接 fork（`mj.Renderer(height=240, width=320)`、头相机位姿、`240*320*3` FFI 协议完全一致），
2265 的 `rig.py` 明确注释位姿来自 *"INTACT-Zero's 320x240 head view"*。参考 myjepa 则把头相机渲染成
**2048×1152**（腕 144×192）——**比官方规格多约 28× 像素**，是有意偏离。像素多确实让位姿估计更容易，
所以参考的 99.9% 部分是在**偏离规格、更轻松的观测设置**上取得的；我们的 99.5% 是在**官方分辨率**
工作单元（且臂更宽、伺服更软）上取得的。二者不可直接对比——而且我们的分辨率**不是我们调低的旋钮，
它就是规格本身**。

## 约束与 FFI 协议

- **纯 Rust，零外部 crate**（`Cargo.toml` 的 `[dependencies]` 为空）；禁用
  `std::fs/env/net/process`、`include_bytes!/include_str!`。
- **纯 RGB 输入**：跨 FFI 只有 230400 字节帧进、相机索引 / 14-DOF 关节向量 / done 出。
- C ABI：`policy_new() -> *Policy`、`policy_step(p, rgb, out) -> i32`、`policy_free(p)`。
  - 返回 `0/1/2`：请求 head/wrist0/wrist1 相机帧（下一轮传入 `rgb`）；
  - 返回 `3`：`out[14]` 为关节目标，执行一步仿真；
  - 返回 `4`：结束。
- 策略在独立线程运行，通过同步通道与 FFI 交换帧/动作，保证回放确定性。

## 运行

```bash
cargo build --release                                  # 编译策略 .so
.venv/bin/python -m benchmark.generate                 # 生成 dev/standard/perturbed（固定主种子）
.venv/bin/python -m benchmark.evaluate --split dev --jobs 24 --out reports/dev.json
.venv/bin/python -m benchmark.evaluate --split standard --jobs 24 --out reports/standard.json
.venv/bin/python -m benchmark.evaluate --split perturbed --jobs 24 --out reports/perturbed.json
.venv/bin/python -m unittest benchmark.test_benchmark -v   # 审计
.venv/bin/python misc/record_videos.py                   # 录制 5 任务视频到 media/
```

评测依赖：`mujoco`、`numpy`（视频另需 `imageio-ffmpeg`、`pillow`）。

辅助/诊断脚本位于 `misc/`（已把仓库根目录加入 `sys.path`，请在仓库根目录下以
`python misc/<脚本>.py` 运行）：

```bash
.venv/bin/python misc/diagnose.py <seed> [...]        # 打印指定 seed 的完整成功判据明细
.venv/bin/python misc/snap.py <seed> [steps...]       # 在指定仿真步渲染头相机快照
.venv/bin/python misc/survey_cube.py [trace <seed>]   # dev 上 cube 漂移分布
.venv/bin/python misc/calib_wrist.py [task] [cam]     # 腕相机物体质心标定
```

## 目录

```
src/lib.rs            纯 Rust 策略（视觉/运动学原语 + Controller + C ABI）
benchmark/            Python 评测 harness：scene/rig/glyphs/generate/evaluate/rust_bridge/test_benchmark
reports/              dev/standard/perturbed 评测报告（含逐局结果与代码/输入 SHA-256）
media/                5 任务演示视频
misc/                 辅助脚本：record_videos / diagnose / snap / survey_cube / calib_wrist
runs/                 验证清单（val_trials）与迭代报告
```
