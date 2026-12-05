@echo off
cd /d "%~dp0"
".venv\Scripts\labelme.exe" data\ore_raw --labels data\ore_raw\labels.txt --validate-label exact
