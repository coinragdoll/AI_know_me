# 重启常驻通道:改完代码后让新代码生效(进程只在启动时读一次代码与数据库)。
#
# 顺序有讲究——必须先停看门狗:它每 5 分钟巡检一次,发现通道任务不是 Running
# 就立刻拉起,会在重启窗口里把刚停掉的旧进程又带起来,变成新旧两份并存。
#
# 只动 feishu / web 通道任务与其进程:不碰睡眠固化、OSS备份(它们不需要重启),
# 也不碰手工开的 CLI(main.py 不带 --instance,匹配不上)。
#
# 任务一律按 Action 里的 ASCII 参数匹配,不在源码里硬编码中文任务名
# (PS 5.1 无 BOM 时按 ANSI 读源码,中文字面量会损坏)。
# 同理,下面所有 Write-Host 的字面量只用 ASCII;任务名是运行时从
# Get-ScheduledTask 取的,打印出来是好的。
#
# 用法:
#   powershell -ExecutionPolicy Bypass -File scripts\restart-channels.ps1
param(
    [int]$SettleSeconds = 3   # 起通道后等多久再验证,冷启动要建库、连长连接
)
$ErrorActionPreference = 'Continue'

$wd = Get-ScheduledTask | Where-Object { $_.Actions.Arguments -match 'watchdog\.ps1' }
$ch = Get-ScheduledTask | Where-Object { $_.Actions.Arguments -match 'main\.py (feishu|web) --instance' }
if (-not $ch) { throw 'no channel task found - run install-service.ps1 first' }

Write-Host "watchdog: $(@($wd).Count)  channel: $(@($ch).Count)"
Write-Host ''

# 1. 先摘看门狗,再停通道
foreach ($t in $wd) {
    Stop-ScheduledTask -TaskName $t.TaskName -ErrorAction SilentlyContinue
    Write-Host "stop watchdog : $($t.TaskName)"
}
foreach ($t in $ch) {
    Stop-ScheduledTask -TaskName $t.TaskName -ErrorAction SilentlyContinue
    Write-Host "stop channel  : $($t.TaskName)"
}
Start-Sleep -Seconds 2

# 2. 清残留进程。Stop-ScheduledTask 不保证收干净整棵进程树:任务是隐藏
#    PowerShell 托管 python.exe,而 venv 的 python.exe 只是启动 stub,
#    真正干活的是它拉起的 python3.X.exe 子进程——两层都得清。
#    进程名可能是 python3.X.exe / pythonw3.X.exe,按 Name LIKE 匹配。
$killed = 0
foreach ($pattern in @('python%', 'pythonw%')) {
    Get-CimInstance Win32_Process -Filter "Name LIKE '$pattern'" |
        Where-Object { $_.CommandLine -match 'main\.py (feishu|web) --instance' } |
        ForEach-Object {
            Write-Host "kill PID $($_.ProcessId) ($($_.Name))"
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
            $script:killed++
        }
}
Write-Host "killed: $killed"
Start-Sleep -Seconds 1

# 3. 起通道,确认站住了再放看门狗回去
foreach ($t in $ch) {
    Start-ScheduledTask -TaskName $t.TaskName
    Write-Host "start channel : $($t.TaskName)"
}
Start-Sleep -Seconds $SettleSeconds
foreach ($t in $wd) {
    Start-ScheduledTask -TaskName $t.TaskName
    Write-Host "start watchdog: $($t.TaskName)"
}

Write-Host ''
Write-Host '--- final state ---'
Get-ScheduledTask |
    Where-Object { $_.Actions.Arguments -match 'watchdog\.ps1|main\.py (feishu|web) --instance' } |
    ForEach-Object { "{0,-24} {1}" -f $_.State, $_.TaskName }

Write-Host ''
Write-Host '--- processes ---'
$alive = Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" |
    Where-Object { $_.CommandLine -match 'main\.py (feishu|web) --instance' }
foreach ($p in $alive) {
    $tail = $p.CommandLine -replace '^.*main\.py ', 'main.py '
    "{0,-8} {1}" -f $p.ProcessId, $tail
}
Write-Host "alive: $(@($alive).Count) (stub + real child, so 2 per channel is normal)"
