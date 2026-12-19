@echo off
chcp 65001 >nul
title 跨语言检索增强演示
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo 没有找到 python，请先安装 Python 3.10 以上版本。
  pause
  exit /b 1
)
python app.py
pause
