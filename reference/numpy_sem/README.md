# NumPy SEM 参考实现

保留手写的串行 CG/GLL 谱元实现，用于理解几何、自由度、单元积分和装配，以及对照主实现。后续 DG、吸收边界和反演业务在 Firedrake 主线开发；这里保留弹性、声学、流固三个算例。

从项目根目录运行，不需要 Firedrake：

```powershell
uv run --locked python -m reference.numpy_sem.cases --case elastic
uv run --locked python -m reference.numpy_sem.cases --case acoustic
uv run --locked python -m reference.numpy_sem.cases --case coupled
uv run --locked python -W error -m unittest discover -s reference/numpy_sem/tests -t . -v
```

输出到 `output/reference/`。使用 Python 3.13+ 的 uv 环境。与主实现共用 `my_specfem/materials.py`、`wavelets.py`、`observables.py`、`io.py`，参考模块不导入 Firedrake。

| 阅读顺序 | 责任 |
| --- | --- |
| `mesh.py` | 结构化六面体连通性、材料区域、边界和内部邻接面。 |
| `sem.py` | GLL 规则，完整网格的 SpectralGrid 几何，指定单元的 SpectralDomain 场编号、取值、装配及点插值。 |
| `acoustic.py`、`elastic.py` | 装配集中质量，按单元计算刚度作用。 |
| `acquisition.py` | 绑定 PointStencil 的源和接收器。 |
| `coupling.py` | 跨物理域的面节点、权重、固体外法向及双向载荷。 |
| `time_integration.py` | NumPy 状态上的显式 Newmark。 |
| `forward.py` | 求加速度、推进和采样。 |
| `cases.py` | 三个参考算例及命令行入口。 |

场为 `(domain_node,component)`，单元场为 `(domain_element,i,j,k,component)`，三个 GLL 轴沿参考 x/y/z。梯度末轴是物理方向。同域单元共享场节点，装配时累加贡献；流固界面同一几何点在两域分别拥有势和位移自由度。

流固算例仍使用同一父网格及紧凑的场编号，并保留共享边、台阶界面及反射透射测试。交叉验证从项目根目录运行 `python3 -m tests.crosscheck.compare_numpy`，需要 Firedrake 环境；其坐标排列只用于比较两套 CG 编号。
