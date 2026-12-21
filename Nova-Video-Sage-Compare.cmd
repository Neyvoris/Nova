@echo off
setlocal
cd /d "%~dp0"
echo Two Wan GPU runs: 960x960, 17 frames, 4 steps. Allow several minutes.
echo cuDNN vs approximate Sage INT8. Same input and seed. Conditioning cache disabled.
set "ANSWER="
call Nova-Video-Benchmark.cmd --run --cases 10 --engines v19.2-highres-cudnn,v19.2-highres-sage --reference v19.2-highres-cudnn --profile detailed --fps 16 --cond-cache off --stop-on-failure
