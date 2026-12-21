@echo off
setlocal
cd /d "%~dp0"
echo 720x320 17 frames, 16 fps, Wan FP8, v19.2-native,v19.2-sparse. Allow 1-3 min per run.
echo Experimental temporal sparsity. Check motion and consistency.
call Nova-Video-Benchmark.cmd --run --cases 8 --engines v19.2-native,v19.2-sparse --fps 16 --profile detailed --reference v19.2-native --dense-every 5 --density 0.5 --cond-cache off
