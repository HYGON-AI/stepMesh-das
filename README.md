# stepMesh-das

面向海光 HCU 的 StepMesh 下游适配版，支持 Attention 与 FFN 分离部署。两端通过 ibverbs 传输显存张量。

上游项目 [stepfun-ai/StepMesh](https://github.com/stepfun-ai/StepMesh/tree/bd564801bc2c4284cc0b1dbf2b05506625bf12e6) 使用 [Apache-2.0](LICENSE) 许可证。本仓库基于上游 `rocm` 分支的提交 `bd564801bc2c4284cc0b1dbf2b05506625bf12e6`，适配了 ROCm 构建、设备后端和跨节点 RDMA 通信。

Modified by Hygon Information Technology Co., Ltd.

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| [`include/ps/`](include/ps/) | C++ 接口。[af_tensor_app.h](include/ps/af_tensor_app.h) 定义了 Attention 端的 `AFTensorWorker` 和 FFN 端的 `AFTensorServer`。 |
| [`src/`](src/) | 通信核心，包括节点管理、消息收发和 [RDMA 张量传输](src/rdma_transport.h)。 |
| [`src/backend/`](src/backend/) | 设备后端。[rocm_backend.cc](src/backend/rocm_backend.cc) 负责 HIP 设备选择、显存管理和流同步。 |
| [`fserver/`](fserver/) | Python 接口。[setup.py](setup.py) 将 [C++ 绑定](fserver/csrc/ops.cc) 编译为 `fserver_lib` 扩展。 |
| [`tests/`](tests/) | [C++ 测试](tests/utests/)、[ROCm 后端与双机校验](tests/rocm/)和 [FServer 运行示例](tests/fserver/)。 |
| [`build.sh`](build.sh) · [`CMakeLists.txt`](CMakeLists.txt) · [`cmake/`](cmake/) | 构建入口、C++ 编译目标和依赖配置。 |
| [`tools/`](tools/) · [`tracker/`](tracker/) | 依赖安装、代码检查和分布式任务启动脚本。 |
| [`docs/`](docs/README.md) | C++ 与 Python API、通信后端和环境变量说明。 |

## 构建

### 1. 准备环境

两端均需 DTK、匹配的 HIP 版 PyTorch、Python 开发头文件、setuptools、CMake 3.22+ 和 C++17 编译器。Ubuntu 可用以下命令安装基础工具和 RDMA、ZeroMQ 开发包。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake python3-dev python3-pip python3-setuptools \
    libibverbs-dev librdmacm-dev libzmq3-dev
```

在已安装 HIP 版 PyTorch 的 Python 环境中检查版本。如果 `torch.version.hip` 输出 `None`，请先切换到与 DTK 匹配的 PyTorch 环境。

```bash
cmake --version
python3 -c 'import torch; print("PyTorch", torch.__version__, "HIP", torch.version.hip)'
```

### 2. 获取源码并编译

```bash
git clone https://github.com/HYGON-AI/stepMesh-das.git
cd stepMesh-das
./build.sh
```

脚本先用 CMake 构建 C++ 静态库和测试程序，再用当前 Python 环境编译并导入扩展。默认产物为 `cmake_build/libaf.a`、`cmake_build/tests/utests/` 下的测试程序和仓库根目录的 `fserver_lib*.so`。

### 3. 按需调整构建选项

未设置 `ROCM_HOME` 或 `ROCM_PATH` 时，脚本依次查找 `/opt/dtk` 和 `/opt/rocm`。默认架构包含 `gfx906`、`gfx926`、`gfx928`、`gfx936`、`gfx938`。StepMesh 通过 C++ 调用 HIP 和 PyTorch，实际支持范围取决于本机软件栈。

| 命令 | 用途 |
| --- | --- |
| `ROCM_HOME=/opt/dtk ./build.sh -j 8` | 指定工具链目录，使用 8 个并行编译任务。 |
| `./build.sh --gpu-targets 'gfx936;gfx938'` | 覆盖默认架构。多个目标用分号分隔，整个列表用引号包裹。 |
| `./build.sh --cpp-only` | 仅构建 C++ 库和测试程序。此模式仍需 HIP 版 PyTorch。 |
| `./build.sh --wheel` | 将 Python 扩展和 `fserver` 包打包到 `dist/`，生成可安装的 wheel。 |

使用 DTK 时，构建日志会用通用名称显示 HIP 运行库和平台宏，传给编译器和链接器的参数保持原值。若安装目录无法自动识别，可设置 `STEPMESH_HCU=1` 启用该显示方式。

## 运行时环境变量

在支持该选项的 DTK 上，`GPU_STREAMOPS_CP_WAIT` 控制 [FServer 的 `hipStreamWaitValue32`](fserver/csrc/private.hpp) 如何等待 CPU 写入通知标志。

| 取值 | 等待方式 |
| --- | --- |
| `1`（默认） | 由命令处理器（CP）等待标志达到目标值。 |
| `0` | 由 GPU 上的等待 kernel 轮询标志。 |

`import fserver` 会在导入 PyTorch 前设置默认值。FServer 单卡、多卡启动脚本和 `tests/rocm/run_two_node.sh` 也会在启动子进程前设置该值。显式设置的 `0` 或 `1` 会保留。

该变量对整个进程生效。直接导入 `fserver_lib` 会跳过 Python 包的默认设置。如果直接使用扩展，或应用在导入 `fserver` 前已初始化 HIP，请在启动进程时指定取值。

```bash
GPU_STREAMOPS_CP_WAIT=1 python3 your_script.py
GPU_STREAMOPS_CP_WAIT=0 ROLE=server bash tests/fserver/run_multi_gpu.sh
```

## 验证构建

默认构建完成后，在仓库根目录确认 Python 扩展的加载路径，并在至少一张 HCU 可见的环境中运行后端测试。

```bash
python3 -c 'import fserver, fserver_lib; print(fserver_lib.__file__)'
./cmake_build/tests/utests/stepmesh_rocm_backend_test
```

第一条命令应输出当前仓库下的 `fserver_lib*.so` 路径，第二条应输出 `HIP_BACKEND PASS`。使用 `--cpp-only` 时只需运行第二条。

跨节点运行时，容器须能访问 GPU、RDMA 设备和 PCI 拓扑，网卡驱动须支持注册显存。通信验证见[双机张量校验（每机 1 卡）](tests/README.md#rocm-and-two-node-rdma-tests)和[FServer 双机示例（每机 8 卡）](tests/README.md#b-two-node-example)。

[项目介绍](Introduction_cn.md) · [API 文档](docs/README.md) · [Apache 2.0 许可证](LICENSE)
