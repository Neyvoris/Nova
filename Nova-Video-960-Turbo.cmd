@echo off
setlocal
cd /d "%~dp0"
echo 960x960 81 frames, 16 fps, Wan FP8, v19.2-turbo. Long GPU job. Budget 30+ min. Actual time unknown.
echo Experimental temporal sparsity. Check motion and consistency.
echo Requires rife-ncnn-vulkan. 41 native frames to 81. Motion can change.
call Nova-Video-Benchmark.cmd --run --cases 9 --engines v19.2-turbo --fps 16 --profile detailed
