@echo off
@REM Pythonのハッシュ値の生成を固定する
@REM setやdictなどのハッシュ値に依存する処理の再現性に影響する
set PYTHONHASHSEED=42
python %1