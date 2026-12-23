# 架构与设计

[English](design.md) | [简体中文](design.zh-CN.md)

`gsinspect` 只根据一个室内 3D Gaussian Splatting（3DGS）重建模型的 PLY 文件进行检查。它的工作方式类似验收员：先通览全屋，再建立检查清单，然后结合测量从多个视角细查高风险对象，最后输出带证据的报告。

## 范围

**做：** 端到端检查、风险排序、带证据的发现、单文件 HTML 报告。

**不做：** 读取或要求原始照片和相机位姿；判断模型是否忠实于真实场景；修复重建结果；在基准上评测性能。

由于没有原始照片，发现描述的是重建结果的**自洽性与合理性**。结构上看似合理但实际错误的部分无法与真实结构区分，这类结论标记为 `suspected`。大片模糊且高斯稀疏、可能只是未被拍摄覆盖的区域单独报告为 `suspected_unobserved_region`，不计入缺陷。

## 设计原则

1. **测量归工具，判断归模型。** 深度、平面度、跨视角一致性和高斯统计由确定性 Python 代码计算；VLM 负责提出疑点、决定下一步看哪里、解释现象。
2. **模型只发高层意图，不输出相机位姿。** VLM 要求环绕目标或从某个方向看；几何规划器生成位姿并剔除不可达或被遮挡的候选。
3. **每条发现都有证据。** 发现至少要引用本次会话中渲染的一张视图；`confirmed` 发现还需要带有支持该缺陷类型的异常标记的测量。
4. **渲染有预算。** 每次渲染和模型调用都计入逐目标和场景预算，agent 可以看到剩余额度。

## 组件

```
                  脚本（阶段编排、预算、文件接口）
                                 │
              ┌──────────────────┴──────────────────┐
              │                                     │
        VLM agent 循环                        检查地图（JSON）
        （逐目标对话）                        views / targets / findings
              │
        按名称调用工具
              │
   ┌──────────┴──────────┐
   │ 几何规划             │  候选位姿、可达性、遮挡
   │ 工具层（Python+GPU） │  渲染 RGB/深度/不透明度、测量
   └─────────────────────┘
```

- `scene/`：PLY 读取与 3DGS 激活变换、标准坐标系、规范化（上方向、地面、尺度 `H`）、占据栅格与自由空间。
- `render/`：相机约定与 gsplat 封装，在标准坐标系中返回 RGB、深度和不透明度。
- `survey/`：自由空间站位采样、通览视图渲染、合法性检查与联络图。
- `inventory/`：VLM 清单提示词、校验、二维到三维抬升、合并、按家族整合和风险评分。
- `planning/`：目标周围球面上的候选位姿、自由空间与高度检查、遮挡检查、环绕渲染。
- `calib/`：场景基线分位数（基元统计、深度展布、跨视角一致性）及深度/跨视角辅助函数。
- `tools/`：agent 工具实现及其 JSON schema。
- `vlm/`：DeepSeek 后端、JSON 提取与修复、响应缓存、提示词。
- `agent/`：队列构建、逐目标工具调用循环、预算、会话状态、检查地图持久化和证据规则。
- `report/`：HTML 报告生成与固定词表。
- `state.py`：`View`、`Target`、`Finding`、`Budget`、`TargetState` 数据记录。

## 各阶段

### 0. 规范化（Normalize）

读取标准 3DGS PLY 并应用激活变换，然后：

- **上方向。** 对高不透明度高斯中心用 RANSAC 拟合平面；选择一侧占主导、存在垂直大平面且位于分布低端的平面作为地面，其余场景所在的一侧为上。自动选择失败时，渲染 6 行候选朝向图供手动选择（`--up` 或 `scenes.yaml` 中的 `up:`）。
- **尺度。** 用地面到顶部的距离 `H` 作为长度单位；如果检测到天花板平面，`H` 为地面到天花板，否则为地面到沿上方向 98% 分位的距离。
- **自由空间。** 按不透明度加权体素化高斯，在房间轮廓内相机高度层取连通自由区域，并留出离障碍物的安全距离。

输出：标准坐标系（`frame.json`）、占据/自由空间栅格（`occupancy.npz`）、俯视图和方向候选图。

### 1. 通览（Survey）

在自由空间中以最远点采样选择 6–12 个站位。每个站位渲染 8 个水平方向和 4 个向下方向（RGB、深度、不透明度）。如果视图大面积透明或距离极近，则拒绝该站位并补充采样。保存视图记录和逐站位联络图。

### 2. 清单（Inventory）

把每个站位的视图和清单提示词发给 VLM，返回物体名称、二维框、材质/结构标签、类型提示和通览时可见的异常。脚本校验框，使用框中心深度抬升到三维，合并名称匹配且中心接近的观测，并整合剩余碎片。墙、地面和天花板成为表面目标，异常区域成为区域目标。

整合后的检查清单、风险表、元数据和标注俯视图写入 `02_inventory/`。

### 3. 基线（Baseline）

不调用 VLM，计算场景级分布：物体目标的基元统计、深度展布分块、通览视图对的跨视角深度/颜色差异。工具使用这些分位数校准异常标记。基线写入 `04_agent/scene_baseline.json`。

### 4. Agent 细查

合并清单目标，按风险生成队列（语义标签、基元异常、通览覆盖、家族限流和语义必查名称），然后在独立对话中检查每个目标。

对每个目标，agent 看到目标条目、风险摘要、基线说明、预算以及最多几张通览上下文图（目标用框标出）。随后调用工具：

- `orbit` / `look_from` / `zoom` 获取视图；
- `show_depth` / `depth_layers` / `cross_view_check` / `planarity` / `primitive_stats` 测量可疑区域；
- `record_finding` 登记带证据的发现；
- `close_target` 以 verdict 结束目标检查。

每张渲染视图都可以带有来自几何检查或 VLM 存在性确认的 `target_visible` 标记。`target_visible=false` 的视图不能作为发现证据。已确认发现需要支持性测量标记；规则位于 `src/gsinspect/agent/evidence_rules.yaml`。

每个目标结束后持久化检查地图：`inventory_merged.json`、`queue.json`、`views.json`、`findings.json`、`target_states.json`、`budget.json`、`run_summary.json`、`target_logs/`。

### 5. 报告（Report）

生成包含 7 个章节的单文件离线 HTML 报告：场景概览、检查清单、带证据和测量的发现卡片、表面检查、疑似未观测区域、覆盖说明，以及包含调用/token 统计和复现命令的附录。词表与状态说明来自 `src/gsinspect/report/glossary.yaml`。

## 坐标约定

- 标准坐标系：`z` 向上，地面在 `z = 0`，长度单位为 `H`。
- 高斯参数保留在重建坐标系中；渲染前只把相机变换回重建坐标系，因此不需要旋转球谐系数。
- 相机使用 OpenCV 约定：`x` 右、`y` 下、`z` 朝前；位姿是 4×4 的相机到世界矩阵。

## 数据模型

```
View      { id, pose, fov, purpose, target_id?, images{rgb, depth, alpha} }
Target    { id, kind: object|surface|region, name, family, center, extent,
            tags[], seen_in[], risk{}, position_confidence, observations[],
            anomaly[], plane? }
Finding   { id, target_id, type, severity, location, status,
            evidence_views[], measurements[], hypothesis, evidence_bbox?,
            measurement_flags[] }
Budget    { max_scene_api_calls, targets{views, api_calls, verify_calls} }
TargetState { target_id, status, verdict, termination_reason, finding_ids[],
              directions_checked[], views_used, api_calls_used, summary }
```

## 配置与可复现性

所有数值参数位于 `configs/default.yaml`；场景路径和场景级覆盖位于 `configs/scenes.yaml`。每次运行都会写出配置快照、环境快照（不含 API key）和日志。随机过程使用配置的 `seed`（默认 0）。

## 已知限制

- 室内场景需要地面/墙面结构才能通过规范化和通览；室外场景（例如围绕物体的 360 度拍摄）会在这些闸门失败。
- 真实墙面浮雕（护墙板、门框、踢脚线等）会被 `planarity` 计入表面残差，需要结合证据视图判断。
- 靠墙或空间紧张的对象可能只能获得部分环绕视图。
- `remove_and_rerender` 因果验证尚未实现。
- VLM 可能漏检细微缺陷或产生误报；证据规则可以降低但不能消除这个问题。
