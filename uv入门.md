# uv 入门：Isaac Lab 项目环境

这份文档介绍如何使用 `uv` 管理 Isaac Sim、Isaac Lab 和 Unitree RL Lab 的 Python 环境。

## 1. uv 是什么

`uv` 是一个 Python 环境和软件包管理工具，可以用来：

- 创建虚拟环境；
- 安装 Python 软件包；
- 查看已安装的软件包；
- 保持项目依赖与系统 Python 隔离。

本项目使用的虚拟环境是：

```text
~/My_project/env_isaaclab
```

## 2. 激活虚拟环境

进入终端后先执行：

```bash
source ~/My_project/env_isaaclab/bin/activate
```

看到命令行前面出现下面的内容，说明环境已激活：

```text
(env_isaaclab)
```

退出环境：

```bash
deactivate
```

## 3. 查看 Python 是否正确

激活环境后执行：

```bash
which python
python --version
```

正确结果中的 Python 路径应类似：

```text
/home/wangzishuo/My_project/env_isaaclab/bin/python
```

也可以直接指定环境中的 Python，不依赖激活状态：

```bash
~/My_project/env_isaaclab/bin/python --version
```

## 4. 安装软件包

推荐明确指定目标 Python：

```bash
uv pip install --python ~/My_project/env_isaaclab/bin/python 软件包名
```

例如安装 ONNX 导出依赖：

```bash
uv pip install --python ~/My_project/env_isaaclab/bin/python onnx onnxscript
```

这里：

- `uv pip install`：安装 Python 软件包；
- `--python .../env_isaaclab/bin/python`：安装到指定虚拟环境；
- `onnx onnxscript`：要安装的软件包名称。

安装多个包时可以写在同一条命令中：

```bash
uv pip install --python ~/My_project/env_isaaclab/bin/python numpy scipy matplotlib
```

## 5. 查看已安装的软件包

```bash
uv pip list --python ~/My_project/env_isaaclab/bin/python
```

查看某个包的信息：

```bash
uv pip show --python ~/My_project/env_isaaclab/bin/python onnxscript
```

检查某个包是否可以导入：

```bash
~/My_project/env_isaaclab/bin/python -c "import onnxscript; print('安装成功')"
```

## 6. 在项目中运行 Python

```bash
cd ~/My_project/unitree_rl_lab
source ~/My_project/env_isaaclab/bin/activate
python scripts/list_envs.py
```

也可以不激活环境，直接使用完整路径：

```bash
cd ~/My_project/unitree_rl_lab
~/My_project/env_isaaclab/bin/python scripts/list_envs.py
```

## 7. 训练 Unitree H1

```bash
cd ~/My_project/unitree_rl_lab
source ~/My_project/env_isaaclab/bin/activate

python scripts/rsl_rl/train.py \
  --task Unitree-H1-Velocity \
  --num_envs 256 \
  --headless \
  --logger tensorboard
```

## 8. 从检查点继续训练

```bash
python scripts/rsl_rl/train.py \
  --task Unitree-H1-Velocity \
  --num_envs 256 \
  --headless \
  --logger tensorboard \
  --resume \
  --load_run 训练目录名 \
  --checkpoint model_5000.pt
```

例如：

```bash
--load_run 2026-11-13_19-55-32
--checkpoint model_5000.pt
```

## 9. 查看 TensorBoard

```bash
cd ~/My_project/unitree_rl_lab
source ~/My_project/env_isaaclab/bin/activate
tensorboard --logdir logs/rsl_rl
```

浏览器打开：

```text
http://localhost:6006
```

## 10. 测试训练好的模型

使用检查点的完整路径：

```bash
python scripts/rsl_rl/play.py \
  --task Unitree-H1-Velocity \
  --num_envs 1 \
  --checkpoint /home/wangzishuo/My_project/unitree_rl_lab/logs/rsl_rl/unitree_h1_velocity/训练目录/model_5000.pt
```

如果出现 `No module named 'onnxscript'`，安装：

```bash
uv pip install --python ~/My_project/env_isaaclab/bin/python onnx onnxscript
```

## 11. 常见错误

### `No module named ...`

说明当前虚拟环境缺少软件包。使用下面的格式安装：

```bash
uv pip install --python ~/My_project/env_isaaclab/bin/python 软件包名
```

### 安装到了错误的 Python

检查当前 Python：

```bash
which python
```

或者始终使用完整路径：

```bash
uv pip install --python ~/My_project/env_isaaclab/bin/python 软件包名
```

### `python: command not found`

先激活环境：

```bash
source ~/My_project/env_isaaclab/bin/activate
```

### 远程 USD 资源下载失败

如果出现 `arrow_x.usd` 找不到，检查 H1 配置中的：

```python
debug_vis=False
```

它会关闭速度箭头可视化，减少对远程资源的依赖。

## 12. 最重要的原则

每次安装依赖前，确认目标是：

```text
~/My_project/env_isaaclab/bin/python
```

不要使用系统 Python 安装 Isaac Lab 相关依赖，也不要混用另一个 Conda 环境。
