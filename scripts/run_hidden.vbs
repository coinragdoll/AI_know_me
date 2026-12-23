' 无窗口启动器:供计划任务经 wscript.exe 调用,以隐藏窗口方式运行指定命令。
' 背景:任务直接跑 powershell.exe -WindowStyle Hidden 存在启动竞态,
'      控制台窗口会在被隐藏前先闪现一下(看门狗每 2 分钟跑一次,频繁弹窗)。
'      wscript 属于 GUI 子系统,自身不创建控制台;再以样式 0 启动子进程,
'      全链路都不会有窗口出现在交互桌面。
' 用法:wscript.exe scripts\run_hidden.vbs "<powershell.exe>" "<完整参数>"
If WScript.Arguments.Count < 2 Then WScript.Quit 1
CreateObject("WScript.Shell").Run WScript.Arguments(0) & " " & WScript.Arguments(1), 0, True
