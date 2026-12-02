#!/bin/bash
# 轨迹收集监控脚本 — 每次运行追加一条记录到监控文档

PROJECT_DIR="/new_disk1/jiayue_pu_data/code_ready"
DOC="$PROJECT_DIR/docs/trajectory_collection_monitor.md"
TRAIN_DIR="$PROJECT_DIR/data/trajectories/train"
LOG_DIR="$PROJECT_DIR/logs/phase1_act_agent"

TIMESTAMP=$(date '+%Y-%m-%d %H:%M CST')
TRAJ_COUNT=$(ls "$TRAIN_DIR" 2>/dev/null | wc -l)
LOG_COUNT=$(ls "$LOG_DIR" 2>/dev/null | wc -l)
FAILED=$((LOG_COUNT - TRAJ_COUNT))

VLLM_STATUS="❌ 已停止"
kill -0 75980 2>/dev/null && VLLM_STATUS="✅ 运行中 (PID 75980)"

COLL_PID=$(pgrep -f "collect_trajectories.py" | head -1)
COLL_STATUS="❌ 已停止"
[ -n "$COLL_PID" ] && COLL_STATUS="✅ 运行中 (PID $COLL_PID)"

LATEST_TASK=$(ls -lt "$TRAIN_DIR" 2>/dev/null | awk 'NR==2{print $9}' | sed 's/_[a-f0-9]*\.jsonl//')
LATEST_TIME=$(ls -lt "$TRAIN_DIR" 2>/dev/null | awk 'NR==2{print $6, $7}')

GPU6=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | awk -F',' 'NR==7{print "util:"$1" mem:"$2}')
GPU7=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | awk -F',' 'NR==8{print "util:"$1" mem:"$2}')

# 追加到文档
cat >> "$DOC" <<EOF

### $TIMESTAMP

| 指标 | 数值 |
|------|------|
| train 轨迹文件数 | **$TRAJ_COUNT / 200** |
| phase1 日志文件数 | $LOG_COUNT（失败/跳过约 $FAILED 条） |
| vLLM 进程 | $VLLM_STATUS |
| 轨迹收集进程 | $COLL_STATUS |
| GPU 6 | $GPU6 |
| GPU 7 | $GPU7 |
| 最近完成任务 | \`$LATEST_TASK\`（$LATEST_TIME） |

EOF

echo "[$TIMESTAMP] 已记录：traj=$TRAJ_COUNT/200, logs=$LOG_COUNT, failed≈$FAILED | vLLM:$VLLM_STATUS | collect:$COLL_STATUS"

# 自动重启：collect 已停止 且 轨迹未达到 200 条
if [ -z "$COLL_PID" ] && [ "$TRAJ_COUNT" -lt 200 ]; then
    RESTART_LOG="$PROJECT_DIR/logs/collect_restart_$(date +%Y%m%d_%H%M%S).log"
    nohup /new_disk4/jiayue_pu/.local/bin/uv --project "$PROJECT_DIR" run python "$PROJECT_DIR/scripts/collect_trajectories.py" \
        --config "$PROJECT_DIR/config.yaml" --data-dir "$PROJECT_DIR/data" \
        > "$RESTART_LOG" 2>&1 &
    NEW_PID=$!
    echo "[$TIMESTAMP] ⚠️  collect 已停止（traj=$TRAJ_COUNT/200），自动重启 PID=$NEW_PID → $RESTART_LOG"
    echo "[$TIMESTAMP] ⚠️  auto-restarted collect PID=$NEW_PID" >> "$PROJECT_DIR/logs/monitor_collection.log"
fi
