$action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument "`"C:\Users\admin\OneDrive\Desktop\mental\start_silent.vbs`""
$trigger = New-ScheduledTaskTrigger -AtLogon
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable
Register-ScheduledTask -TaskName "MentalHealthApp" -Action $action -Trigger $trigger -Settings $settings -RunLevel Highest -Force
Write-Host "Mental Health App registered as startup task successfully!"
