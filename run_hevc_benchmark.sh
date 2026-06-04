#!/bin/bash
# HEVC benchmark 一键启动脚本——在 tmux / screen 里跑，独立于任何 Claude 会话。
#   用法:  tmux new -s hevc          # 新建持久会话
#          bash run_hevc_benchmark.sh # 起 server + 跑 benchmark
#          (Ctrl-b d 脱离, 9h 后回来 tmux attach -t hevc 看结果)
set -u
OPENPI=/home/kailong/FangTao/openpi
REPO=/home/kailong/FangTao/Codehub/EmbodiedComp
WEIGHTS=/home/kailong/pi_ur5_weights/pi05_ur5_lift_2/exp01/19999
UV=/home/kailong/miniconda3/bin/uv
CONDA=/home/kailong/miniconda3/bin/conda

# 1) 起 Pi0.5 server(先清掉旧 server，确保新 server 在本 tmux 会话里独立存活)
pkill -f "serve_policy.py" 2>/dev/null && sleep 3
echo "[$(date +%H:%M:%S)] 启动 Pi0.5 server..."
CUDA_VISIBLE_DEVICES=0 nohup "$UV" run --directory "$OPENPI" scripts/serve_policy.py \
    policy:checkpoint --policy.config=pi05_ur5 --policy.dir="$WEIGHTS" \
    > "$OPENPI/server.log" 2>&1 &
for _ in $(seq 1 80); do
  ss -tlnp 2>/dev/null | grep -q ":8000" && break
  sleep 3
done
if ss -tlnp 2>/dev/null | grep -q ":8000"; then
  echo "[$(date +%H:%M:%S)] server 就绪 (:8000)"
else
  echo "server 启动失败，请看 $OPENPI/server.log"; exit 1
fi

# 2) 跑 HEVC benchmark
echo "[$(date +%H:%M:%S)] 启动 HEVC benchmark -> data/benchmark/pi05_hevc/ ..."
cd "$REPO" || exit 1
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl "$CONDA" run --no-capture-output -n Ecomp2 python pi.py
echo "[$(date +%H:%M:%S)] 完成! 结果在 $REPO/data/benchmark/pi05_hevc/"
