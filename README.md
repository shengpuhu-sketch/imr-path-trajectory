# 柱状障碍环境下的路径与轨迹规划

本项目是《智能移动机器人》课程“路径与轨迹规划实验”的完整实现。程序在随机生成的
三维柱状障碍环境中规划一条无碰撞的最短路径，并生成按顺序精确通过全部路径点、
位置二阶连续且满足速度/加速度约束的平滑轨迹。

- 作者：胡圣普（学号 22632031），浙江大学 控制科学与工程学院
- 仓库地址：<https://github.com/shengpuhu-sketch/imr-path-trajectory>
- 运行环境：Python 3.8+，仅依赖 NumPy 与 Matplotlib

## 运行方式

```bash
git clone https://github.com/shengpuhu-sketch/imr-path-trajectory.git
cd imr-path-trajectory
pip install -r requirements.txt
python main.py
```

运行后将依次显示两张结果图，并同时保存到 `figures/`：

1. `figures/path_result.png`：三维环境与规划路径（由 `FlightEnvironment.plot_cylinders()` 绘制）；
2. `figures/trajectory_result.png`：`x(t)`、`y(t)`、`z(t)` 轨迹及离散路径点。

环境默认使用固定随机种子（`IMR_SEED=0`）以保证结果可复现；如需随机环境，可执行
`set IMR_SEED=random`（Windows）或 `export IMR_SEED=random`（Linux/macOS）后再运行。

## 算法流程

1. **膨胀占据栅格**：以 0.1 m 分辨率将 20 m × 20 m 水平面栅格化，圆柱按
   `r + 0.2 m（环境安全距离）+ 0.3 m（规划裕度）` 膨胀，保证路径与障碍物保持安全间距。
2. **八邻域 A\***：采用 octile 启发式，禁止对角切角，在栅格图上得到最优路径。
3. **视线捷径**：以 0.05 m 间隔做线段碰撞检测，贪心地连接最远可见路点，将数百个
   栅格节点压缩为 3–10 个路点，路径长度较未简化栅格路径缩短约 3.2%。
4. **三维抬升**：柱体高度贯通，按弧长线性分配高度，得到长度最优的三维折线。
5. **加密自然三次样条**：按不超过 1 m 的弦长插入辅助节点后插值，得到精确通过原始
   路点的 C² 连续几何曲线，并抑制长短段交替引起的样条过冲。
6. **曲率约束速度规划**：由 `v_cap = min(v_max, sqrt(a_lat/κ))` 设置局部限速，经
   前向—后向积分、速度平滑与夹持三次样条时间律，生成满足 `|v| ≤ 3 m/s`、
   `|a| ≤ 2 m/s²` 的平滑轨迹。

## 结果概览

以随机种子 0 为例：

| 指标 | 数值 |
| --- | --- |
| A\* 扩展节点数 | 2767 |
| 路径规划耗时 | 约 0.08 s |
| 路径长度 | 23.85 m（直线距离 23.54 m，仅长 1.3%） |
| 路径最小间距 | 0.40 m（要求 ≥ 0.2 m） |
| 轨迹时长 / 长度 | 12.23 s / 23.88 m |
| 峰值速度 / 加速度 | 2.70 m/s / 1.92 m/s² |
| 路径点偏差 | < 1e-12 m |

在 100 个随机环境上的统计（`results/benchmark_summary.json`）：

- 路径规划成功率 100%，平滑轨迹与障碍物碰撞 0 次；
- 路径长度 24.01 ± 0.48 m，平均仅比直线距离长 2.0%；
- 规划耗时 0.098 ± 0.021 s，轨迹生成耗时 0.035 ± 0.006 s；
- 轨迹与障碍物最小间距 ≥ 0.229 m，峰值加速度 ≤ 1.92 m/s²。

## 项目结构

```
.
├── main.py                    # 入口：路径规划 + 两张结果图
├── path_planner.py            # 膨胀栅格 A* + 视线捷径
├── trajectory_generator.py    # 加密三次样条 + 曲率约束速度规划
├── flight_environment.py      # 课程提供的环境（未修改）
├── requirements.txt
├── figures/                   # main.py 输出的两张结果图
├── results/                   # 基准测试的 CSV/JSON 结果
└── tools/
    ├── benchmark.py           # 100 个随机环境的批量评测
    ├── timing.py              # 规划/轨迹两阶段的独立计时
    └── analysis.py            # 统计汇总与报告插图
```

## 复现实验

```bash
python tools/benchmark.py --seeds 100 --resolutions 0.2 0.15 0.1 0.05
python tools/timing.py
python tools/analysis.py
```

## 说明

- `main.py` 按要求调用 `FlightEnvironment.plot_cylinders(path)` 绘制三维路径；为便于保存
  图片，脚本在调用时临时屏蔽了该函数内部的 `plt.show()`，最后统一显示两张结果图。
- 当随机生成的圆柱恰好覆盖起点或终点（100 个随机环境中出现 11 次）时，程序会把端点
  吸附到最近的无碰撞栅格，并照常完成规划。
- 本仓库代码为原创实现，未调用任何第三方路径/轨迹规划库。

## 许可

MIT License，详见 `LICENSE`。
