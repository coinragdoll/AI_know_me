# 看门狗:检查各通道常驻任务是否存活,未运行则立即拉起。
# 由 install-service.ps1 注册为计划任务,每 5 分钟执行一次,
# 兜底通道任务被外部停掉等边角情况(进程崩溃主要由任务自身
# RestartInterval 1分钟/RestartCount 999 自动重启)。
# 注意:任务名通过 -Tasks 参数传入,不在源码中硬编码中文字面量
#       (PS 5.1 无 BOM 时按 ANSI 读取源码,会损坏中文字符)。
param(
    [string]$Tasks = '',        # 逗号分隔的计划任务名列表
    [string]$RefreshTask = ''   # 看门狗任务自身名,每次巡检时续期其重复触发器
)
$ErrorActionPreference = 'Continue'

# 自我续期:重复触发器的 Duration 上限约 42 天,把 Once 触发的
# StartBoundary 重置为当前时间,即可把 40 天重复窗口重新续满
if ($RefreshTask) {
    try {
        $self = Get-ScheduledTask -TaskName $RefreshTask -ErrorAction Stop
        $now = (Get-Date).ToString('s')
        foreach ($t in $self.Triggers) {
            if ($t.Repetition.Interval) { $t.StartBoundary = $now }
        }
        Set-ScheduledTask -InputObject $self -ErrorAction Stop | Out-Null
    } catch {
        Write-Host "看门狗自续期失败: $($_.Exception.Message)"
    }
}

foreach ($name in ($Tasks -split ',')) {
    $name = $name.Trim()
    if (-not $name) { continue }
    try {
        $task = Get-ScheduledTask -TaskName $name -ErrorAction Stop
        if ($task.State -ne 'Running') {
            Start-ScheduledTask -TaskName $name
            Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') 拉起 $name"
        }
    } catch {
        Write-Host "任务不存在或启动失败: $name ($($_.Exception.Message))"
    }
}
