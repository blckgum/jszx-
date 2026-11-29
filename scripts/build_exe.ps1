<#
CampusMotion Windows 一键打包脚本
==============================================
用法（在仓库根目录）：

    powershell -ExecutionPolicy Bypass -File scripts/build_exe.ps1
    # 只构建能起界面、不做推理的瘦包（不装 torch/ultralytics，几分钟出包）
    powershell -ExecutionPolicy Bypass -File scripts/build_exe.ps1 -Slim
    # 指定解释器 / 输出目录
    powershell -ExecutionPolicy Bypass -File scripts/build_exe.ps1 -Python "C:\Python311\python.exe"

产物: dist/CampusMotion/CampusMotion.exe（整目录拷贝即分发，勿只拷 exe）。
#>

param(
    [string]$Python = "",
    [switch]$Slim,
    [switch]$Console,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $repoRoot

Write-Host "[1/5] 选择解释器" -ForegroundColor Cyan
if (-not $Python) {
    $venvPython = Join-Path $repoRoot ".venv-jszx\Scripts\python.exe"
    if (Test-Path $venvPython) {
        $Python = $venvPython
    } else {
        $Python = (Get-Command python -ErrorAction Stop).Source
    }
}
Write-Host "      使用: $Python"

Write-Host "[2/5] 检查 PyInstaller" -ForegroundColor Cyan
& $Python -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    if ($SkipInstall) { throw "未安装 PyInstaller，且指定了 -SkipInstall" }
    Write-Host "      安装 pyinstaller ..." -ForegroundColor Yellow
    & $Python -m pip install --upgrade pyinstaller
}

if (-not $SkipInstall) {
    Write-Host "[3/5] 安装运行期依赖（fastapi/uvicorn 启用 WebSocket 帧推流）" -ForegroundColor Cyan
    & $Python -m pip install "fastapi>=0.115" "uvicorn[standard]>=0.32" "python-multipart>=0.0.9" "pyyaml>=6.0"
    if (-not $Slim) {
        Write-Host "      提示: torch 需事先按 README 用 cu128 索引安装，本脚本不代装以免装成 CPU 版" -ForegroundColor Yellow
    }
}

Write-Host "[4/5] 清理旧产物" -ForegroundColor Cyan
foreach ($p in @("build", "dist")) {
    $target = Join-Path $repoRoot $p
    if (Test-Path $target) { Remove-Item -Recurse -Force $target }
}

Write-Host "[5/5] 执行 PyInstaller" -ForegroundColor Cyan
$pyInstallerArgs = @("--noconfirm", "--clean", "--distpath", (Join-Path $repoRoot "dist"), "--workpath", (Join-Path $repoRoot "build"), "app_packaging/campusmotion.spec")
$prevConsole = $env:CM_CONSOLE
$env:CM_CONSOLE = if ($Console) { "1" } else { "0" }
try {
    & $Python -m PyInstaller @pyInstallerArgs
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller 构建失败（退出码 $LASTEXITCODE）" }
} finally {
    if ($null -eq $prevConsole) {
        Remove-Item Env:CM_CONSOLE -ErrorAction SilentlyContinue
    } else {
        $env:CM_CONSOLE = $prevConsole
    }
}

$exePath = Join-Path $repoRoot "dist\CampusMotion\CampusMotion.exe"
if (-not (Test-Path $exePath)) { throw "未找到产物: $exePath" }

Write-Host ""
Write-Host "构建完成: $exePath" -ForegroundColor Green
Write-Host "分发方式: 整个 dist\CampusMotion 目录打包成 zip；运行产物写入该目录下的 runs\\analysis" -ForegroundColor Green
Write-Host "冒烟测试: & '$exePath' --web --port 8123  然后浏览 http://127.0.0.1:8123/" -ForegroundColor Green
