# stepMesh-das

面向海光 HCU 的 [StepMesh](https://github.com/stepfun-ai/StepMesh/tree/bd564801bc2c4284cc0b1dbf2b05506625bf12e6) 下游适配版，支持 Attention 与 FFN 分离部署。两端通过 ibverbs 传输显存张量。发送端在提交 RDMA 写之前刷新 HDP，接收端在数据全部到齐后刷新 HDP。

## 构建

两端均需 DTK、匹配的 HIP 版 PyTorch、Python 开发头文件、setuptools、CMake 3.22+ 和 C++17 编译器。Ubuntu 还需 `libibverbs-dev`、`librdmacm-dev` 和 `libzmq3-dev`。容器须能访问 GPU、RDMA 设备和 PCI 拓扑，网卡驱动须支持注册显存。

```bash
git clone https://github.com/HYGON-AI/stepMesh-das.git
cd stepMesh-das
./build.sh
```

脚本优先查找 `/opt/dtk`，可用 `ROCM_HOME` 指定安装目录。默认在源码目录构建 C++ 库、测试程序和 Python 扩展。用 `./build.sh --wheel` 可在 `dist/` 生成安装包。

默认架构与 [rccl-dtk](https://github.com/HYGON-AI/rccl-dtk/blob/91d196820ad9531754a4f0337b6beea38cb6511b/CMakeLists.txt#L54-L61) 一致，包含 `gfx906`、`gfx926`、`gfx928`、`gfx936`、`gfx938`。可用 `./build.sh --gpu-targets 'gfx936;gfx938'` 覆盖。StepMesh 通过 C++ 调用 HIP 和 PyTorch，实际支持范围取决于本机软件栈。

## 双机 RDMA 测试

两端各用 8 张卡，需 Bash 5.1+ 和 GNU `timeout`。先在服务端启动调度器和 8 个 server。

```bash
ROLE=server bash tests/fserver/run_multi_gpu.sh
```

在另一台机器上，将示例 IP 替换为服务端输出的调度器 IPv4 地址，默认端口为 8123。

```bash
scheduler_ip=192.0.2.10
ROLE=worker RNIC=brainpf_bond0 bash tests/fserver/run_multi_gpu.sh "$scheduler_ip"
```

没有 `brainpf_bond0` 时，脚本会根据调度器路由选择 RDMA 接口并打印实际网卡。8 个 worker 都输出 `worker test done` 且两端脚本退出码均为 0 表示通过。

已在 DTK 26.04、PyTorch 2.11.0 和 `gfx938` 上验证双机各 8 卡的单 QP 和双 QP 通信。单卡双机用例及 HDP 日志检查见[测试说明](tests/README.md#rocm-and-two-node-rdma-tests)。

[项目介绍](Introduction_cn.md) · [API 文档](docs/README.md) · [Apache 2.0 许可证](LICENSE)
