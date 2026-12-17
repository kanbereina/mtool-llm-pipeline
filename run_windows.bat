@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ========================================================================
echo   MTool LLM Pipeline · 多模型翻译精修工具 v2
echo ========================================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10+ 并勾选 Add to PATH。
    pause
    exit /b 1
)

python -c "import httpx, tqdm" >nul 2>nul
if errorlevel 1 (
    echo [初始化] 首次运行，正在安装依赖 httpx / tqdm / orjson ...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请手动执行 pip install -r requirements.txt
        pause
        exit /b 1
    )
)

set "INPUT_JSON=%~1"
if "%INPUT_JSON%"=="" (
    echo 提示：可直接把 MTool 导出的 .json 文件拖到本脚本图标上！
    echo.
    set /p "INPUT_JSON=请拖入或输入 MTool JSON 路径后按回车: "
)
set "INPUT_JSON=%INPUT_JSON:"=%"

if not exist "%INPUT_JSON%" (
    echo [错误] 文件不存在: %INPUT_JSON%
    pause
    exit /b 1
)

echo.
echo 请选择运行模式:
echo   [1] 按 config.json 运行 (建档后暂停核对人名称呼 -^> 全量翻译 -^> 精修) [推荐]
echo   [2] 全自动不暂停 (直接按 config.json 一键跑完全程)
echo   [3] 纯 DeepSeek 性价比全包 (建档/全量/精修全走 deepseek，拒答切 index_free)
echo   [4] 自建中转站主力 (全量/精修全走 relay，拒答切 index_free)
echo   [5] Dry-Run 仅预览过滤统计与高频说话人 (0 请求)
echo   [6] 从 Step 3 续跑 (仅质检 + 精修合并)
echo.
set /p "MODE=请输入数字 (默认 1): "
if "%MODE%"=="" set "MODE=1"

if "%MODE%"=="1" (
    python pipeline.py "%INPUT_JSON%" --pause-after-worldbuild
) else if "%MODE%"=="2" (
    python pipeline.py "%INPUT_JSON%" --no-pause
) else if "%MODE%"=="3" (
    python pipeline.py "%INPUT_JSON%" --story-provider deepseek --short-provider deepseek --refine-provider deepseek --pause-after-worldbuild
) else if "%MODE%"=="4" (
    python pipeline.py "%INPUT_JSON%" --story-provider relay --short-provider relay --refine-provider relay --pause-after-worldbuild
) else if "%MODE%"=="5" (
    python pipeline.py "%INPUT_JSON%" --dry-run
) else if "%MODE%"=="6" (
    python pipeline.py "%INPUT_JSON%" --from-step 3
) else (
    echo 无效选项。
)

echo.
pause
