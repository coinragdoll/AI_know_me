# 清理所有由 main.py 启动的残留进程(计划任务重装前使用)
# 注意两点:
#   1. python.exe 实际进程名可能是 python3.X.exe,须按 Name LIKE 匹配;
#   2. 常驻通道已改用 pythonw(无窗口),进程名 pythonw.exe / pythonw3.X.exe 也要清。
foreach ($pattern in @('python%', 'pythonw%')) {
    Get-CimInstance Win32_Process -Filter "Name LIKE '$pattern'" |
        Where-Object { $_.CommandLine -match 'main\.py' } |
        ForEach-Object {
            Write-Host ("kill PID " + $_.ProcessId + " (" + $_.Name + ")")
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
}
Write-Host 'cleanup done'
