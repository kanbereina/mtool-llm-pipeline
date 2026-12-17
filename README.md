# MTool LLM Pipeline

面向 **MTool 导出的大型日本游戏 JSON（5MB+ / 数万条文本）** 的高性能异步翻译与精修流水线，适用于日常剧情、角色扮演、互动叙事与模拟经营等各类日语游戏文本，支持 **DeepSeek 官方 API、自建 OpenAI 兼容中转站与 Index-Translate 混合路由**。

## 核心特性

1. **题材解耦与通用配置**：所有脚本的系统 Prompt 均从 `config.json` 动态读取 `game_context` 与 `term_categories`（默认：`人名、称呼、地点、机构、物品、活动、术语`），可按具体作品自由切换风格。
2. **角色口癖与称呼设定卡（`character_bible.md`）**：自动提取高频说话人的代表台词，由大模型提炼每位角色的第一人称、语气口癖与相互称呼，保持全篇人设一致。
3. **统一语境与前文滑窗**：默认关闭双桶分流（`enable_dual_bucket: false`），确保短选项、短回应与日程互动同样享有角色设定卡与 8 句原文前文参考，显著减少日语省略主语造成的指代错乱。
4. **冻结 System Prompt 吃满 Prompt Caching**：将翻译规则、角色设定卡与核心术语表静态冻结在 System Message 中，最大化触发 DeepSeek 与中转站前缀缓存，结束时自动统计缓存命中率。
5. **异常处理与自动二分降级**：当主通道触发内容策略拦截或偶发异常时，自动二分定位单条文本并切换至 `fallback_provider` 补全，保障全量任务无损完成。
6. **深度过滤引擎内部文本**：内置 `skip_rules.txt`，自动跳过编辑器开关变量标签、开发者注释、立绘图层名、脚本代码与资源路径，大幅减少无效 Token 消耗。

## 快速开始

1. 编辑 `config.json`，填入你的 `deepseek` / `relay` 的 `base_url`、`api_key` 和 `model`。
2. Windows 用户可直接将 MTool 导出的 `ManualTransFile.json` 拖到 `run_windows.bat` 图标上，先选 `[5] Dry-Run` 预览过滤统计，再选 `[1]` 开跑。
3. Step 1 跑完后会自动暂停，建议花 1 分钟打开 `workspace/<文件名>/character_bible.md` 和 `glossary.txt` 核对主要角色译名与称呼，保存后按回车即可自动翻完全篇并完成质检精修。

```bash
pip install -r requirements.txt

# 0 请求预览过滤统计与高频说话人
python pipeline.py ManualTransFile.json --dry-run

# 建档后暂停核对，回车自动跑完全程
python pipeline.py ManualTransFile.json --pause-after-worldbuild
```
