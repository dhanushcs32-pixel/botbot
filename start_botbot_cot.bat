@echo off
title BotBot Secure Vault Launcher (CoT)
cd /d "%~dp0"
echo [VAULT] Starting BotBot (CoT) with secure personal_data vault...
echo [INFO] CoT diagnostic UI: %~dp0chat-cot.html
powershell -ExecutionPolicy Bypass -File "%~dp0vault.ps1" run-bot
pause
