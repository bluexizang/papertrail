Option Explicit
Dim shell, filesystem, projectPath, quoted, command
Set shell = CreateObject("WScript.Shell")
Set filesystem = CreateObject("Scripting.FileSystemObject")
projectPath = filesystem.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = projectPath
quoted = Chr(34)
command = quoted & "D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe" & quoted
command = command & " " & quoted & projectPath & "\run.py" & quoted & " desktop --quiet-console"
shell.Run command, 1, False
