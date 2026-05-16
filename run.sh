#!/bin/bash

# ==================== 初始化 ====================
EXPERIMENT_NAME="paper_experiments_$(date +%Y%m%d_%H%M%S)"
RESULTS_DIR="results/paper_results/${EXPERIMENT_NAME}"
mkdir -p "${RESULTS_DIR}"
RESULT_FILE="${RESULTS_DIR}/experiment_summary.txt"

MODELS=("MLP" "DCHMT")
DATASETS=("flickr25k")
HASH_BITS=(8 16 32)

# ==================== 写入头信息 ====================
cat > "${RESULT_FILE}" << EOF
实验名称: ${EXPERIMENT_NAME}
开始时间: $(date)
运行主机: $(hostname)
CUDA版本: $(nvcc --version | grep "release")
PyTorch版本: $(python -c "import torch; print(torch.__version__)")

实验组合:
EOF

# 写入实验组合表头
printf "%-20s %-10s %-10s %-20s\n" "EXP_ID" "MODEL" "DATASET" "HASH_BITS" >> "${RESULT_FILE}"

# ==================== 主循环 ====================
for model in "${MODELS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    for bits in "${HASH_BITS[@]}"; do
      EXP_ID="${model}_${dataset}_${bits}bit"
      # 写入组合信息
      printf "%-20s %-10s %-10s %-20s\n" "${EXP_ID}" "${model}" "${dataset}" "${bits}" >> "${RESULT_FILE}"
      # 记录开始时间
      START_TIME=$(date +%s)
      # 运行实验
      python main.py --mode=train --hash_model="${model}" --dataset="${dataset}" --hash_dim="${bits}" \
                     --result_dir="${RESULTS_DIR}/${model}-${dataset}-${bits}bit" \
                     --epochs=2 --validation_freq=1 --batch_size=32 --hash_lr=0.001
      # 记录结束时间
      END_TIME=$(date +%s)
      ELAPSED=$(date -d@$((END_TIME-START_TIME)) -u +%H:%M:%S)
      echo "实验 ${EXP_ID} 耗时: ${ELAPSED}" >> "${RESULT_FILE}"
    done
  done
done

python summarize_train_xlsx.py --root "${RESULTS_DIR}"

echo "🎉 所有实验完成!"
echo "汇总文件: ${RESULT_FILE}"
