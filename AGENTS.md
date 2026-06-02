@@ ## 1. 项目概览
 
 当前项目已经从基础 2D/3D 路径规划实验，扩展为一个围绕无人机路径规划的本地研究仓库，重点包括：
 
 - 2D 基础路径规划对比
 - 2D 切线剪枝后处理
 - 2D 风场扰动 RRT*
 - 2D 多目标风场路径规划
 - 3D UAV RRT* 低空/爬升代价规划
 - 3D 风场感知路径规划
 - 3D 风场增强采样与自适应查询
 - 3D 多目标风场顺序对比
 - 辅助绘图与实验分析脚本
+- 2D 风场可视化与数据集预览
+- PatchCNN / U-Net 采样引导的数据集生成与训练
+- 论文材料生成脚本
 ---
 
 ## 2. 运行方式
@@ ### 3.2 2D 风场 / 多目标实验
 
 - `demo-2D-wind.py`  
   2D 单目标风场感知 RRT* 实验，使用正式模块 `rrt_star_2d_wind.py`
 
 - `demo-2D-wind-multi.py`  
   2D 多目标风场感知 RRT* 实验，使用正式模块 `rrt_star_2d_wind_multi.py`
 
 - `demo-2D-wind-compare.py`  
   2D 原始 RRT* 与风场感知 RRT* 对比，可视化风场
 
 - `demo-2D-wind-order-compare.py`  
   用于比较多目标访问顺序策略的实验脚本
 
+- `demo-2D-wind-nn-compare.py`  
+  对比启发式风场偏向采样与 PatchCNN 学习采样，属于 NN 引导采样实验入口
+
 - `demo-2D-wind-single.py`
 - `demo-2D-wind-v2.py`  
   这两个也是 2D 风场实验入口，改动前先确认其是否仍被 README 或文档引用
@@ ## 4. 地图脚本
@@ ### 4.1 2D 地图
 
 当前主要地图脚本：
 
 - `map2D-1.py`
 - `map2D-2.py`
+- `map2D-2-wind-corridor.py`
 - `map2D-3.py`
+- `map2D-4.py`
 - `map2D-5.py`
 - `map2D-2-wind.py`
 
 这些脚本通常都提供统一入口：
 
 - `build_map()`
 
 新增地图时，建议保持这个约定，并同步更新对应 demo 的 `MAP_FILES`。
@@ ## 5. 正式规划器实现位置
@@ 当前仓库里与本地研究强相关的文件包括：
 
 - `rrt_star_tangent.py`
 - `rrt_connect_tangent.py`
 - `rrt_star_tangent3D.py`
 - `rrt_connect_tangent3D.py`
 - `rrt_star_uav3d.py`
 - `rrt_star_uav3d_complex.py`
 - `rrt_star_uav3d_wind.py`
 - `rrt_star_uav3d_wind_enhanced.py`
 - `rrt_star_uav3d_wind_multi.py`
 - `rrt_star_2d_wind.py`
 - `rrt_star_2d_wind_multi.py`
+- `nn_sampling_patch.py`
 
 ### 5.1 当前已经通过 `sample_search/__init__.py` 导出的本地扩展
@@ ## 6. 风场相关现状
@@ ### 6.1 2D 风场
 
-2D 风场目前主要是“鸭子类型”挂在 `Grid` 对象上的本地约定，常见字段包括：
+2D 风场目前存在两套并行约定：
+
+- `Grid` 已提供正式的 dense 2D 风场写入接口，常见调用为 `set_dense_wind_2d(wind_x, wind_y)`；
+- 一些早期 2D 脚本仍然通过“鸭子类型”把风场挂在 `Grid` 对象上，常见字段包括：
 
 - `wind2d_enabled`
 - `wind2d_base`
 - `wind2d_layers`
 - `wind2d_metadata`
 
 这些字段常见于：
 
 - `demo-2D-wind.py`
 - `demo-2D-wind-multi.py`
 - `demo-2D-wind-compare.py`
 
-2D 风场尚未像 3D 一样完全沉入 `Grid` 的正式统一接口，因此修改 2D 风场逻辑时，需同时检查脚本侧辅助函数。
+新版数据集与走廊风场脚本更多依赖 `Grid` 的正式 dense 2D 风场能力，例如 `generate_corridor_wind(...)` 与 `generate_multi_source_wind(...)` 配合 `map_.set_dense_wind_2d(wx, wy)`。因此修改 2D 风场逻辑时，需同时检查正式接口与早期脚本侧辅助函数。
@@ ### 6.2 3D 风场
@@ 已存在的关键接口包括：
 
 - `set_wind_field(...)`
+- `set_dense_wind_2d(...)`
 - `clear_wind_field()`
 - `has_wind_field()`
 - `wind_at_point(...)`
 - `average_wind_along_segment(...)`
 - `sample_wind_field(...)`
 
 3D 可视化配套能力在：
@@ ## 7. 文档、脚本与辅助分析文件
@@ ### 7.1 文档目录
 
 - `README.md`  
   面向使用者的主说明文档，若 CLI 或 demo 注册表有变化，最好同步更新
 
 - `AGENTS.md`  
   面向协作代理的仓库快照
 
 - `CLAUDE.md`  
   也是协作说明文件，内容应尽量与 `AGENTS.md` 保持一致
 
+- `NN_TRAINING_README.md`  
+  PatchCNN / 采样网络的数据集生成与训练说明文档
+
 - `docs/`  
   当前已存在，修改前先确认是否有实验记录、论文材料或图表说明依赖它
@@ ### 7.2 辅助脚本
 
 - `plot_adaptive_sampling.py`
 - `plot_sampling_bias.py`
 - `quick_test_wind.py`
 - `test_visualization.py`
+- `demo_dataset_maps_preview.py`
+- `demo_wind_gradient.py`
+- `demo_wind_multi_source.py`
+- `demo_wind_corridor_planner.py`
+- `generate_nn_dataset.py`
+- `train_patchcnn.py`
 
 这些脚本更偏实验分析和快速验证，不属于统一 demo 主入口，但它们经常反映最近的研究方向。
+
+其中与 NN 训练链路直接相关的脚本包括：
+- `scripts/generate_sampling_patch_dataset.py`
@@ ## 8. 生成物与忽略规则
 
 仓库根目录存在不少实验输出图片和文档，例如：
 
 - `*.png`
 - `*.docx`
 
 当前 `.gitignore` 已包含对这类生成物的忽略规则。  
 如果某类新生成物不应纳入版本控制，优先补充 `.gitignore`，而不是默认提交。
+
+当前仓库中还存在明显的离线数据与模型产物目录，例如：
+- `dataset/`
+- `datasets/`
+- `models/`
+
+修改数据生成、训练或评估脚本前，先确认这些目录是“已生成产物”还是“需要保留的输入”，避免误删或误改实验链路。
@@ ## 9. 当前协作注意事项
 
 - 工作区不是干净状态，操作前先看 `git status`
 - 不要假设顶层 demo 只服务于“基础版”路径规划；现在很多脚本是论文实验入口
 - 2D 风场、多目标、3D 风场增强这几条线并行存在，改动前要先确认你影响的是哪条实验链路
+- 当前还多了一条 NN 引导采样实验线，包括 PatchCNN、U-Net 采样热图、离线数据集生成与训练流程
 - 新增 planner 时至少检查三处：
   1. 实现文件本身
   2. `sample_search/__init__.py`
   3. 对应 demo 的 `PLANNER_REGISTRY`
 - 新增地图时至少检查两处：
   1. 地图脚本是否暴露 `build_map()`
   2. 对应 demo 的 `MAP_FILES`
 - 若修改 CLI 参数、默认值或示例命令，记得同步更新 `README.md`
 - 若新增风场字段或路径信息字段，注意 demo 的摘要打印和可视化是否也需要跟进
@@ ## 10. 给后续代理的建议
@@ - 想快速理解 2D 基础入口，先看 `demo-2D.py`
 - 想看 2D 风场单目标/多目标，先看：
   - `demo-2D-wind.py`
   - `demo-2D-wind-multi.py`
   - `rrt_star_2d_wind.py`
   - `rrt_star_2d_wind_multi.py`
 - 想看 3D UAV 主线，先看：
   - `demo-3D.py`
   - `rrt_star_uav3d.py`
 - 想看 3D 风场主线，先看：
   - `demo-3D-wind.py`
   - `rrt_star_uav3d_wind.py`
 - 想看 3D 风场增强实验，先看：
   - `demo-3D-wind-enhanced.py`
   - `rrt_star_uav3d_wind_enhanced.py`
 - 想看多目标顺序比较，先看：
   - `demo-2D-wind-order-compare.py`
   - `demo-3D-wind-multi-compare.py`
   - `rrt_star_uav3d_wind_multi.py`
+- 想看 2D 风场数据与可视化，先看：
+  - `map2D-2-wind-corridor.py`
+  - `demo_wind_gradient.py`
+  - `demo_wind_multi_source.py`
+  - `demo_dataset_maps_preview.py`
+- 想看 NN 引导采样，先看：
+  - `demo-2D-wind-nn-compare.py`
+  - `nn_sampling_patch.py`
+  - `NN_TRAINING_README.md`
+- 想看离线数据集与训练流程，先看：
+  - `generate_nn_dataset.py`
+  - `train_patchcnn.py`
+  - `scripts/generate_sampling_patch_dataset.py`
