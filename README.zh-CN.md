# Tesla V100 加速

[English](README.md)

给 ComfyUI 用的节点，让 NVIDIA Tesla V100（Volta，sm_70）跑 Qwen Image、Qwen Image 2.1、Qwen Rapid，以及 MiniMax-H3 图生视频更快。

![Tesla V100 32GB 加速前后耗时](docs/images/speed-zh.svg)

| 任务 | 加速前 | 加速后 | 画面 |
| --- | ---: | ---: | --- |
| Qwen Image 2.1 编辑 | 43.51 秒 | 23.53 秒 | 默认 TeaCache：相对未缓存结果 42.69 dB PSNR。只开快速编码则逐位相同。 |
| MiniMax-H3 5 秒视频 | 197.3 秒 | 125.5 秒 | 同一 seed 可能略有差别。成片更接近完整 FP32 重算。 |
| Qwen Rapid | 92.1 秒 | 64.7 秒 | 图是正常的。混合精度这次没有 NaN / Inf。 |

<!-- H3: 若节点最终数字不是 197.3 秒 → 125.5 秒，改这一行和柱状图 -->
<!-- H3: 图片 docs/images/h3* -->

## 安装

还没上架 ComfyUI Manager 之前，先用 git clone 安装。<!-- ComfyUI Manager：上架后搜索 Tesla V100 Speed-up。 -->

克隆到 `ComfyUI/custom_nodes`，再重启 ComfyUI：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lotus0000/ComfyUI-Qwen-V100-MixedPrecision.git
```

不用再装别的 Python 包。

## 用法

**Qwen Image 2.1 编辑。** 模型用 FP16 加载，保留 `QwenImage21Cache`。最后一个 LoRA 后面接 `Qwen Image 2.1 TeaCache (V100)`。把 `Text Encode Qwen Image 2.1` 换成 `Text Encode Qwen Image 2.1 (Fast V100)`，`cfg=1` 时保持 `skip_negative` 打开。只有纯 FP16 出现 NaN、Inf 或黑图时，再加 `Qwen V100 Mixed Precision`。示例工作流：`example_workflows/qwen_image_21_edit.json`。

**MiniMax-H3 图生视频。** 把 `MiniMax-H3 V100 Speed-up`（`MiniMaxH3V100`）放在最后一个 LoRA 加载器和采样器之间。MODEL 进，MODEL 出。`enabled` 保持打开。不用编译。
<!-- H3: example_workflows/ 里的两个示例工作流 -->

**Qwen Rapid / Qwen Image。** 最后一个模型补丁或 LoRA 之后、采样之前，接上 `Qwen V100 Mixed Precision`。不要再加一个把计算精度设成 fp16 的 `ModelComputeDtype`。示例工作流：`example_workflows/qwen_rapid.json`。

## 不改什么

节点不改 ComfyUI 核心，也不改你的模型文件。关掉某个节点用它自己的 `enabled`；快速编码把 `skip_negative` 设为 false。不是 sm_70 的显卡上，混合精度会直接报错，MiniMax-H3 加速保持关闭。

## 环境和限制

只在一台 Linux 上的 Tesla V100 32GB 测过。MiniMax-H3 的数字是在 ComfyUI 0.38 上测的。没测过：16GB 显卡、Titan V、Windows。Qwen Image 2.1 需要 ComfyUI 0.37.0 或更新。CUDA 13 已经不再支持 sm_70。

完整表格和测试条件见 [docs/benchmarks.md](docs/benchmarks.md)。原理和全部节点输入见 [docs/how-it-works.md](docs/how-it-works.md)。

## 许可证和致谢

本项目使用 [GPL-3.0](LICENSE)，和 ComfyUI 相同。节点会 import ComfyUI。

- ComfyUI，GPL-3.0。`Text Encode Qwen Image 2.1 (Fast V100)` 按 ComfyUI 的 `TextEncodeQwenImage21` 来写。混合精度的前向按 ComfyUI 的 Qwen Image / Qwen Image 2.1 block 来写。
- [TeaCache](https://github.com/ali-vilab/TeaCache)，Apache-2.0；[ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache)，Apache-2.0。`Qwen Image 2.1 TeaCache (V100)` 用的是 TeaCache 的思路：残差几乎不变就跳过这一采样步。代码是针对 V100 上的 Qwen Image 2.1 写的。
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)，Apache-2.0；Q4_K 布局来自 [llama.cpp](https://github.com/ggerganov/llama.cpp) / GGML，MIT。MiniMax-H3 路径会把 Q4_K 权重解成可用的浮点权重。有一种模式对齐 ComfyUI-GGUF 的 FP16 舍入。

Apache-2.0 和 MIT 的代码可以放进 GPL-3.0 项目里。

点个 star，其他 V100 用户更容易搜到。
