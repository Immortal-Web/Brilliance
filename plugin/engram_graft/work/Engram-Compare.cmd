@echo off
rem Double-click: opens the Engram A/B page (Engram-Compare.ps1). Close this window to stop it.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Engram-Compare.ps1" %*
