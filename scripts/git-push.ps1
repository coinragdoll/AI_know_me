# git-push.ps1 — GitHub 推送自动重试包装
#
# 背景:部分网络环境出境到 github.com 的 443 连接时好时坏,
# 直连 push 经常超时。此脚本自动重试,成功即停。
#
# 用法:
#   powershell -ExecutionPolicy Bypass -File scripts\git-push.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\git-push.ps1 -MaxRetries 8 -WaitSeconds 30
#   powershell -ExecutionPolicy Bypass -File scripts\git-push.ps1 -Branch main -Message "可选:先自动提交"
param(
    [string]$Remote = 'origin',
    [string]$Branch = 'main',
    [int]$MaxRetries = 5,
    [int]$WaitSeconds = 20,
    [string]$Message = ''
)
$ErrorActionPreference = 'Continue'  # git 进度写 stderr,不能开 Stop,否则会被误判为错误
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    # 可选:带上 -Message 时先把所有改动提交
    if ($Message) {
        git add -A
        git commit -m $Message
        # 没有新改动时 commit 返回非零,不算错误
    }

    for ($i = 1; $i -le $MaxRetries; $i++) {
        Write-Host "=== 推送尝试 $i/$MaxRetries ($Remote/$Branch) ==="
        $out = & git push $Remote $Branch 2>&1
        $out | ForEach-Object { Write-Host $_ }
        if ($LASTEXITCODE -eq 0) {
            Write-Host "推送成功。"
            exit 0
        }
        if ($i -lt $MaxRetries) {
            Write-Host "失败。等待 $WaitSeconds 秒后重试..."
            Start-Sleep -Seconds $WaitSeconds
        }
    }
    Write-Host "重试 $MaxRetries 次后仍未成功。可稍后再试,或检查是否需要挂代理:"
    Write-Host "  git config --global http.proxy http://127.0.0.1:端口"
    exit 1
} finally {
    Pop-Location
}
