# Qwen3.5-35B-A3B MTP Ascend 试用指南

> 本仓库是跨部门联调使用的公开试用快照，不是 vLLM-Ascend 官方发布版本。
> 请与 [Mengyuyang/verl-mtp](https://github.com/Mengyuyang/verl-mtp)
> 的 `main` 配套使用，不建议单独替换其中一个仓库。

## 1. 固定代码身份

| 组件 | 本次公开试用身份 |
|---|---|
| `Mengyuyang/vllm-ascend-mtp` | `main` |
| vLLM-Ascend 核心代码冻结来源 | `728a937384dee263ce1d914757e637983e14fbe5` |
| `Mengyuyang/verl-mtp` | `main` |
| veRL 核心代码冻结来源 | `468353515abae526b697a36c74e762e3828f096b` |
| 当前仓库声明的 vLLM main-verified 提交 | `1f486d96a17303ce8db8e02be39545b2be338446` |
| vLLM release baseline | `v0.23.0`，不等同于上一行精确提交 |

新仓库 `main` 还包含试用说明提交，因此 HEAD 会晚于“核心代码冻结来源”。

## 2. 环境版本

### 已确认的试用范围

- Qwen3.5-35B-A3B；
- Atlas A3，单节点 16 NPU；
- BF16、未量化 FusedMoE；
- rollout PP=1；
- eager 和 `FULL_DECODE_ONLY` graph 均已由用户确认可运行。

### 当前源码声明的配套依赖

| 组件 | 版本 |
|---|---|
| Python | 推荐 3.11；源码支持 `>=3.10` |
| CANN | `9.0.0` |
| PyTorch | `2.10.0` |
| torch-npu | `2.10.0` |
| transformers | `5.5.4` |
| triton-ascend | `3.2.1` |
| vLLM main-verified | `1f486d96a17303ce8db8e02be39545b2be338446` |

上表是当前源码声明的依赖/API 基线。由于本地没有保存最终 graph/eager 机器的完整
`pip freeze` 和镜像 digest，不把旧 reward=0 日志中的 vLLM 版本冒充为最终环境。

## 3. 推荐安装

优先在已经能运行 Qwen3.5 Megatron/MindSpeed 的 A3 容器中覆盖源码。

```bash
mkdir -p /workspace/mtp-trial
cd /workspace/mtp-trial

git init vllm
git -C vllm remote add origin https://github.com/vllm-project/vllm.git
git -C vllm fetch --depth 1 origin 1f486d96a17303ce8db8e02be39545b2be338446
git -C vllm checkout FETCH_HEAD

cd vllm
VLLM_TARGET_DEVICE=empty python3 -m pip install -e .
cd ..

git clone --recurse-submodules https://github.com/Mengyuyang/vllm-ascend-mtp.git
cd vllm-ascend-mtp
python3 -m pip install --no-build-isolation --no-deps -e .
cd ..

git clone --recurse-submodules https://github.com/Mengyuyang/verl-mtp.git
cd verl-mtp
python3 -m pip install --no-deps -e .
cd ..
```

`--no-deps` 用于避免源码覆盖时意外替换基础容器中已经匹配的 torch、torch-npu、
Megatron 和 MindSpeed。基础依赖不完整时，请先按上游 Ascend 文档准备环境。

不要使用 `verl-mtp/scripts/install_vllm_mcore_npu.sh` 安装本次组合；该脚本仍可能安装旧
vLLM/vLLM-Ascend release。

安装后必须完全停止并重新创建旧 Ray/vLLM worker。

## 4. 身份检查

```bash
git -C /workspace/mtp-trial/vllm rev-parse HEAD
git -C /workspace/mtp-trial/vllm-ascend-mtp rev-parse HEAD
git -C /workspace/mtp-trial/verl-mtp rev-parse HEAD

python3 -c "import torch, torch_npu, vllm, vllm_ascend, verl; print('torch', torch.__version__); print('torch_npu', torch_npu.__version__); print('vllm', vllm.__version__); print('vllm_path', vllm.__file__); print('vllm_ascend_path', vllm_ascend.__file__); print('verl_path', verl.__file__)"

python3 /workspace/mtp-trial/vllm-ascend-mtp/collect_env.py
python3 -m pip show torch torch-npu vllm vllm-ascend verl transformers triton-ascend ray
npu-smi info
```

## 5. graph / eager 配置

其他训练配置继续使用原有 Qwen3.5 Megatron/MindSpeed 配置。

共同 MTP 配置：

```bash
export VLLM_USE_V1=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
```

```bash
actor_rollout_ref.model.mtp.enable=True \
actor_rollout_ref.model.mtp.enable_train=True \
actor_rollout_ref.model.mtp.enable_rollout=True \
++actor_rollout_ref.model.mtp.method=mtp \
++actor_rollout_ref.model.mtp.num_speculative_tokens=5 \
actor_rollout_ref.rollout.load_format=dummy \
actor_rollout_ref.rollout.dtype=bfloat16 \
actor_rollout_ref.rollout.disable_log_stats=False \
actor_rollout_ref.rollout.calculate_log_probs=True \
++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
```

eager：

```bash
actor_rollout_ref.rollout.enforce_eager=True
```

ACLGraph：

```bash
actor_rollout_ref.rollout.enforce_eager=False \
++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY \
++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
```

`+` 或 `++` 前缀取决于字段是否已存在于 Hydra schema。graph/eager 共用同一个
storage-stable native reload 生命周期。
`load_format=dummy` 表示 rollout 先按结构初始化，再由 veRL 在线同步 actor 权重。

## 6. 验收要求

至少执行两个完整训练 step，并保存版本与日志。

检查：

- actor 更新后第二次 rollout 正常；
- MTP loss 和 actor/rollout logprob 为有限值；
- 无 `weight_loader`、mixed layout、reload poisoned 错误；
- 可用时出现 `rollout/spec_accept_rate` 与 `rollout/spec_accept_length`；
- graph/eager 分别留存日志。

acceptance 与 reward 是两个不同指标；任何一个单独都不能证明权重同步正确。

## 7. 本仓库修改的职责

本仓库没有新增 Qwen3.5 模型，也没有重写 ModelRunner。主要职责是：

1. 为 Ascend unquantized FusedMoE 提供 native layerwise reload layout hook；
2. 使用 vLLM 公共 layerwise reload，把新值写回 ACLGraph 捕获的原 storage；
3. 新建 Parameter 时只保留公开 callable `weight_loader`；
4. 对 dynamic EPLB、mixed layout 等未验证状态 fail closed；
5. 产生 request-scoped speculative decode counters，交给配套 veRL。

配套 veRL 负责 target/drafter 拓扑、bucket ownership、平台分流、失败传播和 trainer 指标。

## 8. 当前边界

当前只声明 Atlas A3、Qwen3.5-35B-A3B、BF16/unquantized FusedMoE、rollout PP=1、
eager 或 `FULL_DECODE_ONLY`、标准在线权重更新。

暂不声明 W8A8/W4A8/FP8/QAT、dynamic EPLB、rollout PP>1 全部 rank、任意 vLLM main
提交或生产 SLA。

mutation 后失败必须销毁并重建 rollout worker，不能在同一个 worker 上 fallback 或重试。

完整的 veRL 配置、验证清单和问题反馈格式请阅读：

- [Mengyuyang/verl-mtp 的试用说明](https://github.com/Mengyuyang/verl-mtp/blob/main/MTP_TRIAL_GUIDE_ZH.md)
