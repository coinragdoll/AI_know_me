# 将「知我」助理注册为 Windows 计划任务,实现后台常驻:
#   - 开机自启 + 用户登录时自启
#   - 进程失败后自动重启(1 分钟间隔,最多 999 次)
#   - 看门狗任务每 5 分钟巡检一次,通道任务停止后立即拉起
#     (进程崩溃主要由任务自身 RestartInterval 1分钟/RestartCount 999 兜底,
#      看门狗只管任务被外部停掉等边角情况)
#   - 无运行时长限制,日志由程序自身写入 logs\(见 assistant/storage/logfile.py)
# 注意:
#   1. 任务直接启动 python.exe。不能经 cmd /c 或 .bat 中转——
#      cmd 按 ANSI 代码页解析命令行,会损坏项目路径中的中文字符。
#   2. 路径一律用 $PSScriptRoot 运行时推导,不在脚本里硬编码中文路径字面量
#      (PS 5.1 无 BOM 时按 ANSI 读取源码,会损坏中文字符)。
# 用法:
#   powershell -ExecutionPolicy Bypass -File scripts\install-service.ps1              # 默认实例 me
#   powershell -ExecutionPolicy Bypass -File scripts\install-service.ps1 -Instance wife  # 家人实例
#   powershell -ExecutionPolicy Bypass -File scripts\install-service.ps1 -ConsolidateOnly  # 只装睡眠固化任务,不重启通道
#   powershell -ExecutionPolicy Bypass -File scripts\install-service.ps1 -BackupOnly       # 只装 OSS 备份任务,不重启通道
#   (多实例的任务名、数据目录、日志目录、--instance 参数均按实例名隔离)
param(
    [string]$Instance = 'me',
    [switch]$ConsolidateOnly,
    [switch]$BackupOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    throw "找不到 Python: $py"
}

# 统一的无窗口启动方式:任务调隐藏 PowerShell,由它托管 python.exe。
# 不能用 pythonw.exe——venv 的启动器会再拉起 pythonw3.X.exe 子进程,
# 任务调度器跟踪进程树不稳定(任务状态误报/实例被提前回收)。
function New-PyAction {
    param([string]$PyArgs)
    $q = [char]34  # 双引号字符,避免源码里复杂的反引号转义
    $argument = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command $q& '$py' $PyArgs$q"
    New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $argument -WorkingDirectory $root
}

function Install-Channel {
    param([string]$Name, [string]$Channel, [string]$Desc)

    Unregister-ScheduledTask -TaskName $Name -Confirm:$false -ErrorAction SilentlyContinue
    $action = New-PyAction "main.py $Channel --instance $Instance"
    $triggers = @(
        (New-ScheduledTaskTrigger -AtStartup),
        (New-ScheduledTaskTrigger -AtLogOn)
    )
    $settings = New-ScheduledTaskSettingsSet `
        -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -RestartInterval (New-TimeSpan -Minutes 1) `
        -RestartCount 999 `
        -MultipleInstances IgnoreNew `
        -StartWhenAvailable
    Register-ScheduledTask -TaskName $Name -Action $action -Trigger $triggers `
        -Settings $settings -Description $Desc | Out-Null
    Start-ScheduledTask -TaskName $Name
    Write-Host "已安装并启动: $Name"
}

function Install-Watchdog {
    param([string]$Name, [string[]]$WatchTasks, [string]$Desc)

    Unregister-ScheduledTask -TaskName $Name -Confirm:$false -ErrorAction SilentlyContinue
    $wd = Join-Path $PSScriptRoot 'watchdog.ps1'
    $vbs = Join-Path $PSScriptRoot 'run_hidden.vbs'
    $psArgs = "-ExecutionPolicy Bypass -WindowStyle Hidden -File `"$wd`" -Tasks `"$($WatchTasks -join ',')`" -RefreshTask `"$Name`""
    # 经 wscript + run_hidden.vbs 托管:powershell.exe -WindowStyle Hidden 存在
    # 启动竞态,窗口会先闪现再隐藏(看门狗每 2 分钟一次,弹窗骚扰用户);
    # wscript 属 GUI 子系统不建控制台,再以样式 0 拉起子进程,全程无窗口。
    $action = New-ScheduledTaskAction `
        -Execute 'wscript.exe' `
        -Argument "`"$vbs`" `"$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe`" `"$psArgs`"" `
        -WorkingDirectory $root
    # 重复时长上限约 42 天,取 40 天;脚本每次运行时自我续期(见 -RefreshTask)
    $triggers = @(
        (New-ScheduledTaskTrigger -Once -At (Get-Date) `
            -RepetitionInterval (New-TimeSpan -Minutes 5) `
            -RepetitionDuration (New-TimeSpan -Days 40)),
        (New-ScheduledTaskTrigger -Daily -At '00:00')
    )
    $settings = New-ScheduledTaskSettingsSet `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 5) `
        -MultipleInstances IgnoreNew `
        -StartWhenAvailable
    Register-ScheduledTask -TaskName $Name -Action $action -Trigger $triggers `
        -Settings $settings -Description $Desc | Out-Null
    Start-ScheduledTask -TaskName $Name
    Write-Host "已安装并启动: $Name"
}

function Install-Consolidation {
    param([string]$Name, [string]$Desc)

    # 睡眠固化(用量驱动):每天凌晨 6 点触发,由 --auto 决定是否真正执行:
    # 最近 24 小时对话超过 10 次 → 本次固化;否则静默累计超过 10 天才固化。
    # 机器 6 点未开机时由 -StartWhenAvailable 在开机后补跑。
    Unregister-ScheduledTask -TaskName $Name -Confirm:$false -ErrorAction SilentlyContinue
    $action = New-PyAction "main.py consolidate --auto --instance $Instance"
    $triggers = @(
        (New-ScheduledTaskTrigger -Daily -At '06:00')
    )
    $settings = New-ScheduledTaskSettingsSet `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
        -MultipleInstances IgnoreNew `
        -StartWhenAvailable
    Register-ScheduledTask -TaskName $Name -Action $action -Trigger $triggers `
        -Settings $settings -Description $Desc | Out-Null
    Write-Host "已安装(每天 06:00 触发,由 --auto 按用量决定是否执行): $Name"
}

function Install-OssBackup {
    param([string]$Name, [string]$Desc)

    # OSS 异地备份:每天 06:30(固化任务 06:00 之后)增量上传语音原件+数据库快照。
    # 未配置 .env 中 OSS_* 时任务会跳过并提示,不会报错。
    Unregister-ScheduledTask -TaskName $Name -Confirm:$false -ErrorAction SilentlyContinue
    $action = New-PyAction "main.py backup --instance $Instance"
    $triggers = @(
        (New-ScheduledTaskTrigger -Daily -At '06:30')
    )
    $settings = New-ScheduledTaskSettingsSet `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 30) `
        -MultipleInstances IgnoreNew `
        -StartWhenAvailable
    Register-ScheduledTask -TaskName $Name -Action $action -Trigger $triggers `
        -Settings $settings -Description $Desc | Out-Null
    Write-Host "已安装(每天 06:30 增量备份语音+数据库到 OSS): $Name"
}

# 项目由「AI永生」改名为「知我」,任务名随之变更。旧名字的任务若不清理,
# 会与新任务并存 → 通道/看门狗进程双开。安装新任务前先按当前实例清理旧任务。
function Remove-LegacyTasks {
    if ($Instance -eq 'me') {
        $legacy = @('AI永生-飞书通道','AI永生-Web通道','AI永生-看门狗','AI永生-睡眠固化','AI永生-OSS备份','AI永生-企业微信通道')
    } else {
        $legacy = @("AI永生-$Instance-飞书通道","AI永生-$Instance-Web通道","AI永生-$Instance-看门狗","AI永生-$Instance-睡眠固化","AI永生-$Instance-OSS备份")
    }
    foreach ($t in $legacy) {
        Unregister-ScheduledTask -TaskName $t -Confirm:$false -ErrorAction SilentlyContinue
    }
}

if ($BackupOnly) {
    # 只安装/更新 OSS 备份任务,不碰常驻通道任务
    $bold = if ($Instance -eq 'me') { 'AI永生-OSS备份' } else { "AI永生-$Instance-OSS备份" }
    Unregister-ScheduledTask -TaskName $bold -Confirm:$false -ErrorAction SilentlyContinue
    $bname = if ($Instance -eq 'me') { '知我-OSS备份' } else { "知我-$Instance-OSS备份" }
    Install-OssBackup $bname "知我计划 - OSS异地备份(实例 $Instance):每天06:30增量上传语音原件与数据库快照"
    exit
}

if ($ConsolidateOnly) {
    # 只安装/更新睡眠固化任务,不碰常驻通道任务
    $cold = if ($Instance -eq 'me') { 'AI永生-睡眠固化' } else { "AI永生-$Instance-睡眠固化" }
    Unregister-ScheduledTask -TaskName $cold -Confirm:$false -ErrorAction SilentlyContinue
    $cname = if ($Instance -eq 'me') { '知我-睡眠固化' } else { "知我-$Instance-睡眠固化" }
    Install-Consolidation $cname "知我计划 - 睡眠固化(实例 $Instance):每天06:00触发,用量驱动(--auto)"
    exit
}

if ($Instance -eq 'me') {
    # 默认实例:先清理改名前的「AI永生-*」旧任务,再以「知我-*」重装
    Remove-LegacyTasks
    Install-Channel '知我-飞书通道' 'feishu' '知我计划 - 飞书通道常驻进程(实例 me)'
    Install-Channel '知我-Web通道' 'web' '知我计划 - Web通道常驻进程(实例 me)'
    Install-Watchdog '知我-看门狗' @('知我-Web通道', '知我-飞书通道') '知我计划 - 看门狗,每5分钟巡检通道任务,停止即拉起'
    Install-Consolidation '知我-睡眠固化' '知我计划 - 睡眠固化(实例 me):每天06:00触发,用量驱动(--auto)'
    Install-OssBackup '知我-OSS备份' '知我计划 - OSS异地备份(实例 me):每天06:30增量上传语音原件与数据库快照'
} else {
    Remove-LegacyTasks
    Install-Channel "知我-$Instance-飞书通道" 'feishu' "知我计划 - 飞书通道常驻进程(实例 $Instance)"
    Install-Channel "知我-$Instance-Web通道" 'web' "知我计划 - Web通道常驻进程(实例 $Instance)"
    Install-Watchdog "知我-$Instance-看门狗" @("知我-$Instance-Web通道", "知我-$Instance-飞书通道") "知我计划 - 看门狗(实例 $Instance),每5分钟巡检通道任务,停止即拉起"
    Install-Consolidation "知我-$Instance-睡眠固化" "知我计划 - 睡眠固化(实例 $Instance):每天06:00触发,用量驱动(--auto)"
    Install-OssBackup "知我-$Instance-OSS备份" "知我计划 - OSS异地备份(实例 $Instance):每天06:30增量上传语音原件与数据库快照"
}
Write-Host '完成。日志目录:' "$root\logs\$Instance"
