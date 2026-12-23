# gsinspect — 3D Gaussian Splatting 场景的 Agent 检查器

[English](README.md) | [简体中文](README.zh-CN.md)

![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![cuda](https://img.shields.io/badge/CUDA-gsplat-76b900.svg)

`gsinspect` 输入一个标准 PLY 格式的 3D Gaussian Splatting（3DGS）模型，输出一份带证据截图的检查报告。它不需要相机位姿和原始照片：系统自己完成场景规范化、在房间内选站位通览、用视觉语言模型（VLM）建立检查清单，再由一个可调用工具的 agent 从多个视角并结合测量结果细查高风险对象。

项目面向室内重建场景。由于只有模型本身，它判断的是重建结果是否**自洽、合乎常理**（空洞、重影、模糊、针状伪影、漂浮物、表面不平、跨视角突变等），而不是是否忠实于真实房间。

## 总体架构

```mermaid
flowchart TD
    PLY[3DGS PLY 模型] --> N["0. 规范化 Normalize<br/>上方向 · 地面 · 尺度 H · 占据栅格 · 自由空间"]
    N --> S["1. 通览 Survey<br/>站位选择 · RGB / 深度 / 不透明度视图"]
    S --> I["2. 清单 Inventory<br/>VLM 物体清单 · 抬升到 3D · 合并 · 风险评分"]
    I --> B["3. 基线 Baseline<br/>场景统计量，用于工具标定（不调用 VLM）"]
    B --> A["4. Agent 细查<br/>按风险排序队列 · 逐目标工具调用"]
    A --> R["5. 报告 Report<br/>单文件 HTML，内嵌证据图片"]
    A <--> T["工具：orbit · look_from · zoom · show_depth<br/>depth_layers · cross_view_check · planarity<br/>primitive_stats · record_finding · close_target"]
```

每个阶段读取上一阶段的运行目录并写出自己的产物，单个阶段可以单独重跑。

## 真实场景示例：room

一个真实室内场景的完整运行结果保存在
[`examples/room/`](examples/room/)。示例使用 Mip-NeRF 360 的 **room**
客厅场景（2,389,186 个高斯，538 MB PLY），模型放在 `data/room.ply`。
PLY 本身不提交到仓库；保存的运行结果、产物和示意图位于 `examples/room/`。
来源说明和运行方式见
[`examples/room/README.md`](examples/room/README.md) 和
[`examples/room/run_example.sh`](examples/room/run_example.sh)。

本次运行摘要（DeepSeek `deepseek-flash`，温度 0）：

| 阶段 | 结果 |
|---|---|
| 0 规范化 | 手动上方向 `[-0.0181, -0.1208, 0.9925]`，`H = 1.2344`，`floor_t = -0.1796`，55,083 个占据体素，581 个自由单元格 |
| 1 通览 | 6 个站位，72 个视图，1 次 `too_close` 无效尝试 |
| 2 清单 | 538 条有效条目 → 108 个物体、27 个区域、2 个表面；覆盖 65/72 视图 |
| 3 基线 | 135 个物体目标，21,343 个深度分块，接受 29 对跨视角视图 |
| 4 Agent | 队列 62 个目标：通过 17、缺陷 21、疑似 3、无法到达 13、未查 8（场景调用预算 500/500 耗尽）；发现 38 条（23 条已确认，15 条疑似） |
| 5 报告 | 可离线打开的单文件 `report.html`（7.4 MB），内嵌证据图片 |

下面的图片都来自这次保存的 room 运行结果。

### 步骤 0 — 规范化（Normalize）

估计上方向、地面、尺度 `H` 与标准坐标系，并构建占据栅格和自由空间。示例使用 `configs/scenes.yaml` 中记录的手动上方向，该方向选自下面的候选朝向图。

<p>
  <img src="examples/room/figures/stage0_overview_crop.png" width="42%" alt="room 俯视占据与自由空间图（裁切到房间区域）">
  <img src="examples/room/example_run/00_normalize/strip.png" width="46%" alt="候选上方向图">
</p>

产物：[`00_normalize/frame.json`](examples/room/example_run/00_normalize/frame.json)、
[`overview.png`](examples/room/example_run/00_normalize/overview.png)（完整范围）、
[`strip.png`](examples/room/example_run/00_normalize/strip.png)、
[`occupancy.npz`](examples/room/example_run/00_normalize/occupancy.npz)。
预览图为便于阅读裁切到了房间区域。

### 步骤 1 — 通览（Survey）

在自由空间中选择站位，每个站位渲染 12 张视图（8 个水平方向 + 4 个向下方向），每张视图包含 RGB、深度和不透明度。

<p>
  <img src="examples/room/example_run/01_survey/contact_sheets/s01.png" width="48%" alt="站位 s01 联络图">
  <img src="examples/room/example_run/01_survey/contact_sheets/s02.png" width="48%" alt="站位 s02 联络图">
</p>

产物：[`01_survey/stations.json`](examples/room/example_run/01_survey/stations.json)、
[`01_survey/views.json`](examples/room/example_run/01_survey/views.json)，
以及 [`01_survey/contact_sheets/`](examples/room/example_run/01_survey/contact_sheets/)
下的 6 张联络图。

### 步骤 2 — 清单（Inventory）

VLM 逐站位列出物体、异常区域、墙面和地面；脚本把二维框抬升到三维，合并并计算风险评分。72 张通览视图共得到 538 条有效条目（108 个物体、27 个区域、2 个表面）。下面是裁切后的清单俯视图和一张二维框叠加示例。

<p>
  <img src="examples/room/figures/stage2_inventory_crop.png" width="42%" alt="清单目标俯视图">
  <img src="examples/room/example_run/02_inventory/bbox_overlay/s01/s01_v06.png" width="54%" alt="通览视图 s01_v06 的二维框叠加图">
</p>

产物：[`02_inventory/inventory.json`](examples/room/example_run/02_inventory/inventory.json)、
[`entries.json`](examples/room/example_run/02_inventory/entries.json)、
[`risk_table.json`](examples/room/example_run/02_inventory/risk_table.json)、
[`annotated_overview.png`](examples/room/example_run/02_inventory/annotated_overview.png)、
[`bbox_overlay/`](examples/room/example_run/02_inventory/bbox_overlay/) 和
[`raw/`](examples/room/example_run/02_inventory/raw/) 中的原始 VLM 回复。

### 步骤 3 — 基线（Baseline）

不调用 VLM，计算场景级统计量：物体基元统计、深度展布分块和跨视角一致性。工具使用这些分位数来校准异常标记。

![场景基线统计](examples/room/figures/stage3_baseline.png)

产物：[`04_agent/scene_baseline.json`](examples/room/example_run/04_agent/scene_baseline.json)
（135 个物体目标、21,343 个深度分块、29 对接受的跨视角视图）。

### 步骤 4 — Agent 细查

合并清单目标，按风险生成队列，然后对每个目标使用独立的工具调用对话。示例中队列共 62 个目标（33 个物体、27 个区域、2 个表面）。代表性发现 `F007` 是区域 `r21` 上已确认的 `floater`：通览上下文标出异常区域，agent 放大后调用 `depth_layers`，返回 `multi_layer` 和 `diffuse_depth` 标记支撑“已确认”状态。

![Agent 工具流程](examples/room/figures/stage4_agent_workflow.png)

示例发现记录：

```json
{
  "id": "F007",
  "target_id": "r21",
  "type": "floater",
  "severity": "high",
  "status": "confirmed",
  "evidence_views": ["r21_zoom01"],
  "measurements": ["m01"],
  "measurement_flags": ["multi_layer", "diffuse_depth"],
  "hypothesis": "This patch near the wall corner has no coherent surface: ~40% of rays carry multiple depth layers with large depth spread, so a cluster of low-opacity Gaussians floats in mid-air in front of the corner, likely residual from poor observation/featureless corner geometry during capture.",
  "location_basis": "bbox_backprojection"
}
```

本次运行共登记 38 条发现：33 条常规发现（23 条已确认、10 条疑似），另有 5 条
`suspected_unobserved_region`。全部 38 条的类型分布：floater 12、blur 8、ghosting 5、
suspected unobserved region 5、needle artifact 4、hole 4。Agent 使用了 500/500 次场景调用预算。

产物：[`04_agent/inventory_merged.json`](examples/room/example_run/04_agent/inventory_merged.json)、
[`queue.json`](examples/room/example_run/04_agent/queue.json)、
[`findings.json`](examples/room/example_run/04_agent/findings.json)、
[`target_states.json`](examples/room/example_run/04_agent/target_states.json)、
[`budget.json`](examples/room/example_run/04_agent/budget.json)、
[`run_summary.json`](examples/room/example_run/04_agent/run_summary.json)、
[`target_logs/`](examples/room/example_run/04_agent/target_logs/) 和
[`views.json`](examples/room/example_run/04_agent/views.json)。
体积较大的原始 agent 视图数组未提交；证据图片已内嵌在 `report.html` 中。

### 步骤 5 — 报告（Report）

生成可离线打开的单文件 HTML 报告，内嵌证据图片、检查清单、发现卡片、表面检查、覆盖说明和调用统计。

![报告预览](examples/room/figures/stage5_report_preview.png)

打开完整示例报告：
[`examples/room/example_run/05_report/report.html`](examples/room/example_run/05_report/report.html)。

## 安装

环境要求：Linux、Python >= 3.10（已测试 3.12）、带 CUDA 的 NVIDIA GPU、
[gsplat](https://github.com/nerfstudio-project/gsplat)（已测试 PyTorch
2.4.0+cu121、gsplat 1.5.3）。

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/check_env.py          # 应输出 ALL CHECKS PASSED
```

配置 VLM 后端（不要提交真实 key）：

```bash
cp configs/deepseek.env.example configs/deepseek.env
# 编辑 configs/deepseek.env 并填写 DEEPSEEK_API_KEY
# 或在 shell 中 export DEEPSEEK_API_KEY
python scripts/check_vlm.py          # 应输出 result: PASS
```

## 快速开始

### 运行 room 示例

将 room 场景的标准 3DGS PLY 放到 `data/room.ply`。`configs/scenes.yaml`
已配置好场景条目（包括保存的运行中使用的手动上方向）：

```bash
# 完整流水线
bash examples/room/run_example.sh

# 或手动分阶段运行：
python scripts/run_normalize.py --scene room
# 记下输出的 RUN_DIR，例如 data/runs/room/<timestamp>
python scripts/run_survey.py --run <RUN_DIR>
python scripts/run_inventory.py --run <RUN_DIR>
python scripts/run_baseline.py --run <RUN_DIR>
python scripts/run_agent.py --run <RUN_DIR>
python scripts/run_report.py --run <RUN_DIR>
```

### 使用自己的场景

1. 将标准 3DGS PLY（3 阶球谐，属性包括 `x y z f_dc_* f_rest_* opacity
   scale_* rot_*`）放到 `data/<scene>.ply`。
2. 在 `configs/scenes.yaml` 中登记：

```yaml
scenes:
  my_room:
    ply: data/my_room.ply
    # 可选：重建坐标系中的手动上方向向量
    # up: [0.0, 0.0, 1.0]
```

3. 用 `--scene my_room` 运行各阶段。

如果自动上方向判定失败，`run_normalize.py` 会写出 `00_normalize/strip.png` 并以状态码 2 退出。从候选行中选出正立的一行，使用 `--up X Y Z` 或在场景条目中添加 `up: [x, y, z]`。

可选的环绕调试命令：

```bash
python scripts/run_orbit.py --run <RUN_DIR> --targets o01,o02
```

## 工具

| 工具 | 用途 |
|---|---|
| `orbit` | 围绕目标渲染环绕视图，带可达性与遮挡检查 |
| `look_from` | 从指定方位角和仰角渲染一张视图 |
| `zoom` | 对像素区域用更窄视场角重新渲染 |
| `show_depth` | 深度与不透明度图；可选区域统计与 `alpha_hole` 标记 |
| `depth_layers` | 检测沿视线的多层或弥散深度 |
| `cross_view_check` | 把区域重投影到另一视图并比较深度和颜色 |
| `planarity` | 用通览深度图测量墙面/地面平面度 |
| `primitive_stats` | 统计目标或视图 bbox 内的高斯，并给出场景分位 |
| `record_finding` | 登记校验后的发现；已确认发现必须有测量支持 |
| `close_target` | 结束目标检查并给出 verdict |

词表：缺陷类型 `floater`、`hole`、`blur`、`needle_artifact`、`ghosting`、
`surface_unevenness`、`cross_view_jump`、`implausible_object`、
`suspected_unobserved_region`；发现状态 `suspected` / `confirmed`；严重程度
`low` / `medium` / `high`；目标状态 `pass`、`defect`、`suspected`、
`unreachable`、`not_inspected`、`error`。

## 配置

- `configs/default.yaml`：阈值、渲染设置、预算、提示词、模型后端和报告选项。
- `configs/scenes.yaml`：场景表（PLY 路径与可选的场景级覆盖）。
- `configs/deepseek.env.example`：API key 模板。

配置中的路径都相对仓库根目录解析。随机过程使用 `seed`（默认 0）。

## 输出目录

每次运行写入 `data/runs/<scene>/<timestamp>/`：

```
config_snapshot.yaml   run.log
00_normalize/  frame.json  overview.png  strip.png  occupancy.npz
01_survey/     stations.json  views.json  views/  contact_sheets/
02_inventory/  inventory.json  entries.json  risk_table.json
               annotated_overview.png  bbox_overlay/  raw/
04_agent/      scene_baseline.json  inventory_merged.json  queue.json
               findings.json  target_states.json  budget.json
               run_summary.json  views.json  target_logs/  views/
05_report/     report.html  assets/
```

## 测试

```bash
python -m pytest -q -m "not gpu and not realdata"   # 仅 CPU
python -m pytest -q                                 # 包含 GPU/真实数据测试
```

测试标记：`gpu`（需要 CUDA/gsplat）、`realdata`（需要 `data/room.ply` 或已生成的 room 运行目录）、`slow`。缺少数据时相应测试会自动跳过。

## 项目结构

```
src/gsinspect/
  scene/       PLY 读写、标准坐标系、规范化、占据栅格、自由空间
  render/      相机数学与 gsplat 渲染封装
  survey/      站位选择、通览视图、联络图
  inventory/   VLM 清单、抬升、合并、整合、风险表
  planning/    候选位姿、环绕规划、可达性、遮挡
  calib/       基线统计与深度/跨视角辅助
  tools/       agent 工具与注册表
  vlm/         DeepSeek 后端、JSON 修复、缓存、提示词
  agent/       队列、逐目标循环、会话状态、证据规则
  report/      HTML 报告生成与词表
  state.py     检查地图记录（View、Target、Finding、Budget）
configs/       default.yaml、scenes.yaml、env 示例
scripts/       阶段入口（run_normalize.py ... run_report.py）
examples/      room 示例运行结果、示意图与运行脚本
docs/          架构说明（英文 / 中文）
tests/         单元与集成测试
```

架构、数据格式与设计决策见 [`docs/design.zh-CN.md`](docs/design.zh-CN.md)
（[English](docs/design.md)）。

## 已知限制

- 仅支持室内场景；没有地面/墙面结构的场景会在规范化或通览阶段失败。
- 没有原始照片时，发现只描述模型自洽性，不代表真实房间；`suspected_unobserved_region` 单独列出，不计入缺陷。
- 不支持自动修复。
- 流水线阶段会调用配置的 VLM API；处理敏感场景前请确认服务商的数据处理与费用设置。

## 贡献

欢迎提交 Issue 和 Pull Request。见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

## 许可证

Apache-2.0，见 [`LICENSE`](LICENSE)。
