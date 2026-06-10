---
status: done
date: 2026-06-10
hardware: remote H100 (ssh -p 32483 root@116.238.240.2), GPU0 single-card
goal: 跑通 lightx2v lingbot-world-fast KIVI int4 KV 量化推理
configs:
  - configs/lingbot_fast_i2v_kv_kiviquant_sdpa.json  # 上游 kv_kiviquant config,sage_attn2→torch_sdpa(远端装不了 sageattention)
  - configs/lingbot_fast_i2v_baseline_sdpa.json      # 非量化对照:去掉 kv_quant + kv_offload=true(bf16 KV 单卡放不下)
code: local LightX2V main @ ba618154 + worldmirror attention.py flash_attn 兜底补丁(见 DEPLOY_INFO.txt)
artifacts:
  - outputs/lingbot_fast_kvquant_smoke.mp4   # 720x1280, 153帧, 6MB
  - outputs/lingbot_fast_baseline_smoke.mp4  # 非量化对照(bf16 KV + CPU offload)
related: 远端代码+venv /storage/jinyx5/repo/LightX2V;远端实验目录 /tmp/lightx2v-kvquant(易失)
---

# lingbot-world-fast KV 量化(KIVI int4)跑通记录

**结论**:✅ 单卡 H100 跑通。DiT 163s / VAE 7.7s / 端到端 218s(13 chunks × 4 steps)。
KV 量化验证:日志 `KVCacheManager init ... kv_quant=True` + 推理中持续 `KIVI align` 输出;画面目检无量化伪影。

## runs/ 流水账
| run | 结果 | 原因 |
|---|---|---|
| 040048Z | ✗ exit 1 | base.sh `$PYTHONPATH` unbound(set -u) |
| 040240Z | ✗ exit 1 | triton "0 active drivers"——venv 里残留 triton-3.3.0.dist-info 遮蔽 3.4.0 entry_points |
| 040633Z | ✗ 卡死 | /storage 共享盘写满(0B)→ 写 IO D 状态 hang,日志 0 字节 |
| 041834Z | ✅ exit 0 | 写路径全部移到本地 /tmp 后成功 |
| 064148Z baseline | ✗ OOM | **bf16 KV 单卡放不下**:K/V buffer 各需 28.2GiB,叠加权重超 80GB |
| 064422Z baseline-offload | ✅ exit 0 | bf16 KV + kv_offload=true(KV 驻 CPU pinned),AR 186.0s,峰值 62.0GB |
| 064907Z kvquant-smoke2 | ✅ exit 0 | 量化版复跑采显存:AR 156.4s,峰值 73.8GB |

## 量化 vs 非量化对比(同 seed=42、同输入、同 torch_sdpa)

| | KIVI int4 | bf16 + CPU offload | bf16 KV 驻 GPU |
|---|---|---|---|
| 单卡可跑 | ✅ | ✅ | ❌ OOM(KV 需 56.4GiB) |
| AR 13 chunks | 156–161s | 186.0s(+19%) | — |
| GPU 峰值(采样) | 73.8GB | 62.0GB | — |
| 质量 | 末帧目检干净无伪影 | 参照 | — |

质量量化指标(quant vs offload-baseline,153 帧):全程 PSNR 22.5dB / SSIM 0.82;
**首 10 帧 PSNR 32.5dB,末 10 帧 17.9dB**——典型 AR 误差累积导致的轨迹分叉
(机位/云形渐变偏离),两版末帧各自均干净连贯,非量化伪影。
注意:int4 的显存峰值反而更高,因为它的 KV(压缩后)驻 GPU,而 offload 基线 KV 驻 CPU——
后者是用 +19% 时延换的显存;真正的同位对比对象(bf16 KV 驻 GPU)单卡根本无法运行。

环境搭建坑(transformers 5.x 冲突、flash_attn 硬依赖等)详见会话记录与知识库
「Python-import系统」「远程跑长时-ML-实验的工作流与陷阱 §9」。

## 复跑
远端:`cd /tmp/lightx2v-kvquant && bash run_logged.sh kvquant-smoke run_smoke.sh`
(若容器已重启:本目录 rsync 回远端 /tmp/lightx2v-kvquant 即可,venv/代码在 /storage 持久)
