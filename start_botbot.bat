@echo off
title BotBot Secure Vault Launcher
cd /d "%~dp0"
echo [VAULT] Starting BotBot with secure personal_data vault...
powershell -ExecutionPolicy Bypass -File "%~dp0vault.ps1" run-bot
pause
