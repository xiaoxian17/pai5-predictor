# 排列5预测实验室（pai5-predictor）

独立的 **排列5（万/千/百/十/个，0–9 有序可重复）** 9 大模型按位预测与回测平台，与 `daletou-predictor` 完全隔离、互不影响。

## 特点
- **零外部依赖**：纯 Python 3 标准库实现，Actions 每日几秒钟跑完
- **9 大按位模型**：随机基线、频率统计、贝叶斯（已修复固定种子死锁 Bug）、马尔可夫链、遗漏回归、二阶转移、逻辑加权、遗传算法、集成投票
- **双数据源容错**：优先中国体彩官方 API（`gameNo=350133`），失败自动降级 500 彩票网
- **每日自动更新**：每天北京时间 `22:00` 自动抓开奖、结算回测、预测下期并部署 GitHub Pages
- **按位票数热力表**：直接展示每一位 0–9 的模型票数、最高票与 0 票盲区，以及各票数档位历史命中率

## 启用步骤（中英对照）
1. **开权限**：`Settings` → `Actions` → `General` → `Workflow permissions` 选 **Read and write permissions** → `Save`
2. **开网页**：`Settings` → `Pages` → `Source` 选 **GitHub Actions**
3. **跑第一次**：`Actions` → 左侧选 **Daily Update & Deploy** → 右侧点 **Run workflow**

完成后访问：`https://xiaoxian17.github.io/pai5-predictor/`
