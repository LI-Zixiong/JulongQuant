# JulongQuant · 巨龙量化

A 股量化选股研究框架：因子面板 → 多模型训练 → 预测平滑排序 → 账户级真实账本回测 → 实盘日更与网站展示。

> 2026-12 完成架构重构：执行器/账本/报告分层，live 参数全部收敛到 `configs/strategy.json`，CLI 不再自带生产默认值。重构验收见 `mds/REFACTOR_ACCEPTANCE_20261211.md`（本地文档，不入库）。

## 目录

```text
src/
  account/      执行器：订单撮合、成本、涨跌停/T+1、refill（execution.py）
  portfolio/    权重、平滑排序、live 打分（weights / scoring / live_scores）
  reporting/    账户账本（live_ledger.py）
  pipeline/     基础面板、因子面板、live store、Tushare 客户端
  backtest/     回测引擎与旧入口转发（engine / real_backtest / metrics / portfolio）
  config/       strategy_config（严格 schema）、paths
  data/ models/ experiment/ predict/ train/ utils/
scripts/
  dataset/      daily_update（日更主入口）、live_predict、build_base_panel、calc_factor_panel
  evaluation/   live_portfolio（账本重放）、account_monitor、risk_snapshot、run_full_eval
  experiment/   run_experiment、run_walkforward、tune_experiment
  factor/       audit_factors
  strategy/     strategy
  check/        一致性/隔离性检查
website/        SPA 与 convert_data.py（本地生成，不入库）
tests/          pytest 套件（262 项）
dataset/        input / processed / cache / output（数据与产物，不入库）
```

## 快速开始

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows
pip install -r requirements.txt

# 配置：本地生产配置不入库，从示例复制后按账户/路径修改
cp configs/strategy.example.json configs/strategy.json

python -m pytest tests -q
python -m scripts.evaluation.live_portfolio --strategy flash
```

`configs/strategy.json` 缺失或 schema 不符时，live CLI 会显式报错并提示复制示例，不会回退到硬编码默认值（fail-closed）。示例值只作结构参考，buffer、费率、腿权重等以本地配置为准。

## 配置

`configs/strategy.json`（`schema_version: 1`，整个 `configs/` 除示例外均忽略）：

| 节 | 内容 |
|---|---|
| 顶层 | `exp_dir`、`price_path`、`live_store_root`、`start`、`capital`、`top_n`、`smooth_window` |
| `accounts` | Flash / Pro 的 `models`、`leg_weights`、`buffer_exit_n`、`veto` |
| `costs` | 佣金、最低佣金、印花税、买卖滑点 |
| `veto` | 风险剔除分位数与路径 |
| `timing` | 波动率择时 CSV 与开关 |
| `regime` | 市场状态 CSV 与防守参数 |
| `prediction` | `track_start`、checkpoint/extra 模型标签 |
| `outputs` | 账户与监控产物路径、网站目录 |

覆盖优先级：CLI 显式参数 > 配置；显式 0 视为有效值。`--models` 已废弃（模型由账户配置提供，传入会直接报错）。

## 日常运行

```bash
# 日更演练（不提交 live store）
python -m scripts.dataset.daily_update --dry-run --end-date 20261210

# 正式日更：拉数 → 质量门 → base/factor 增量 → store 提交 → 预测 → 下游（账本/监控/网站）
python -m scripts.dataset.daily_update

# 只跑账本（flash / pro）
python -m scripts.evaluation.live_portfolio --strategy flash
python -m scripts.evaluation.live_portfolio --strategy pro

# 网站、账户监控、风险快照
python -m website.convert_data --dual
python -m scripts.evaluation.account_monitor
python -m scripts.evaluation.risk_snapshot

# 单跑预测
python -m scripts.dataset.live_predict --panel dataset/processed/unified_daily_panel.parquet
```

## 研究与回测

```bash
python -m scripts.dataset.build_base_panel      # 基础面板
python -m scripts.dataset.calc_factor_panel     # 因子面板
python -m scripts.factor.audit_factors          # 因子审计
python -m scripts.experiment.run_experiment     # 端到端实验
python -m scripts.experiment.run_walkforward    # 滚动验证
python -m scripts.experiment.tune_experiment    # 参数调优
python -m scripts.evaluation.run_full_eval      # 策略全量评估
python -m scripts.strategy.strategy             # 策略网格
```

时间切分只用时间序列（禁止随机切分）；回测按收盘到收盘、整数手、T+1、成本可配。

## 当前状态

- 账本重放（2026-07-20 ~ 2026-12-10，98 个交易日，生产配置）：Flash NAV 1.0499 / 权益 209,970.93；Pro NAV 1.0837 / 权益 216,746.04。均为等权 5d 参考账本，不代表实盘收益承诺。
- 测试：`262 passed`；重构后新旧执行器/账本在 Flash/Pro 共 14 张表上精确一致。
- live store：`dataset/cache/live/` 按 generation 落盘，`manifest.json` + `pull_state.json` 记录水位。

## 许可

仅限非商业研究与学习使用，不构成投资建议。历史回测不代表未来收益。见 [LICENSE](./LICENSE)。
