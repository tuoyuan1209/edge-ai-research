# 机器人边端推理研究 · 私人笔记

按每周 8–10 小时规划 12 周，第 13 周用于补测和复现。每周约 2 小时理论、2 小时源码、3–5 小时实验、1 小时总结。时间不足时减少模型种类，保留对照和复现。Mac mini 负责远程编辑、审阅与 research 记录，4070 承担主实验。无公开发布、产品封装或自动上传。

## 每次交给 T3 的公共约定

在 /home/teemo/project/github/edge-ai-research 阅读 README.md，执行指定阶段。先列假设与反例，再沿安装版本的源码追踪一条调用链，记仓库、版本、文件、函数和关键分支。逐项改变量，代码放 labs，原始数据和中文总结放 reports。每次先检查工作树，限定本阶段提交。禁止上传权重、敏感数据和凭据。每阶段末回答“为何变化、证据在哪里、何时失效、下一项实验是什么”。只有可复现实测且校验通过的观察可写 Hindsight research，附提交、环境、样本数、误差和局限，核验目标库。未验证解释留在 Git。

**计量约定** 固定输入、权重、随机种子、设备、精度和形状，记录驱动、运行库、功耗模式、温度及竞争负载。单帧 B=1 优先。构建、冷启动、稳态分开。默认预热 50 次、每配置 3 轮各 200 次，轮换顺序，保存逐次样本及 p50/p95/p99，尾部不稳定时扩大样本。GPU 用同流 Events，主机用单调时钟并等待完成，单列搬运、预处理、排队和后处理。吞吐用完成数除整段墙钟。分别记录框架峰值与进程显存，剖析与测速分开。先定义误差阈值和任务指标，失败也记录。模型仅作载体，用向量、矩阵、固定小 CNN 和注意力块逐步增加复杂度。

## 月一 · 建立可信基线

### S1 第 1–2 周 GPU 执行与测量
第 1 周理解 SM、warp、线程块、异步提交、缓存与带宽。读 PyTorch torch/cuda/streams.py 的 Event.record、elapsed_time 和 aten/src/ATen/native/cuda/BinaryAddSubKernel.cu 的 add_kernel_cuda，画出提交到完成的时间线。第 2 周学习合并访存、共享内存、同步与占用率，读 NVIDIA cuda-samples 的 vectorAdd 和 transpose。
> T3 任务 S1：按公共约定复现 E01，解释三种计时。检查工具链，在隔离环境准备兼容 nvcc，写 CUDA C++ 向量加和朴素/共享内存转置，测试非整块尺寸、128/256/512 线程和连续/跨步访问，CPU 对拍。给出有效 GB/s、误差与异常点，写 S1 报告，区分缓存效应假设和证据。

### S2 第 3–4 周 三种执行路径
第 3 周学习 eager、ONNX 导出、图分区和执行提供者，读 ORT InferenceSession::Initialize 与 GraphPartitioner::Partition。第 4 周学习构建、动态形状和执行上下文，读 TensorRT samples 的 sampleOnnxMNIST 和 common/buffers.h。闭源部分用日志验证。
> T3 任务 S2：按公共约定导出固定权重 CNN，核对 PyTorch、ORT CPU/CUDA、原生 TensorRT FP32 的输出，记录 TF32 策略。对比 B=1/4、固定与动态形状，统一输入输出驻留位置。查节点实际分配和回退，分列构建、加载、首帧、稳态和显存，提交执行路径图和 S2 报告。

## 月二 · 定位瓶颈再优化

### S3 第 5–6 周 图、算子与 Nsight
第 5 周学关键路径和算术强度，读 ORT conv_bn_fusion.cc 与 PyTorch TensorIterator。第 6 周读 CUDA samples 的 matrixMul，理解分块复用、寄存器和访存事务。
> T3 任务 S3：按公共约定用 Nsight Systems 加 NVTX 标注 S2 时间线，选一个热点用 Nsight Compute 检查访存与计算。比较 Conv+BN 折叠前后和逐点算子融合前后，检查优化图、kernel 数与中间张量。另比朴素/分块 GEMM 和库实现。提交无 profiler 复测、热点证据及 S3 报告，权限不足时标明缺失指标。

### S4 第 7–8 周 数值与量化
第 7 周学舍入、溢出、scale、零点与校准，读 ORT quantization/calibrate.py 和 qdq_quantizer.py。第 8 周学分组权重量化与反量化开销，读 matmul_nbits_quantizer.py 或对应版本实现。
> T3 任务 S4：按公共约定用同一已训练轻量模型和固定数据划分比较 FP32/FP16/INT8 QDQ，校准集与评测集分离。在线性层另测 INT4 权重量化和不同组大小。报告任务指标、逐层误差、体积、显存、延迟和实际内核。无原生支持时只报告模拟误差，不推断加速。提交精度预算与 S4 报告。

## 月三 · 系统部署与迁移

### S5 第 9–10 周 数据移动与并发
第 9 周读 PyTorch CUDACachingAllocator.cpp 与 ORT IOBinding，学习页锁定内存、生命周期和复用。第 10 周读 PyTorch CUDAGraph.cpp 与 CUDA samples simpleStreams，理解事件依赖、捕获及地址稳定性。
> T3 任务 S5：按公共约定先逐项比较 pageable/pinned、同步/异步、缓冲复用和 I/O Binding，再比较串行、双缓冲、多流和 Graph replay。让 CNN 与注意力块按固定到达率竞争，核验帧号、跨流依赖、丢帧率、各模型 p99 和总吞吐。提交时间线与 S5 报告。

### S6 第 11–12 周 C++、ROS 2 与硬件迁移
第 11 周读 rclcpp executor.cpp、intra_process_manager.hpp，研究 QoS、队列与回调。第 12 周研究功耗约束、跨平台重建和通信预算，读 TensorRT trtexec 的 sampleInference.cpp。
> T3 任务 S6：按公共约定做离线帧回放，比较独立 C++ 与 ROS 2 节点，记录采集到输出的帧龄、排队、超时和丢帧。先在 4070 跑，再按可用性在 Jetson 重建引擎并记录功耗温度，在 A100 单卡复测后用双卡独立进程对比单卡双模型。分别报告相同负载和饱和吞吐。缺设备列待验证。用离线延迟注入比较本地与模拟卸载，分解编码、传输、排队、推理、返回，标注模拟边界，提交 S6 报告。

第 13 周从干净环境复跑三项关键实验，列出可迁移结论、反例与未决问题。后续端云研究再做真实链路、断网降级和调度策略。
