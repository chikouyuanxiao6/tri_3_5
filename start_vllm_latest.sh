# ====================�~E�~P~F�~N��~C============================
process=`ps aux | grep -v $$ | grep -v sshd | grep -v bash | grep -v PID | awk '{print $2}'`
kill -9 ${process}  >/dev/null 2>&1
pkill -9 -f python3.11
rm -f /dev/shm/psm_* /dev/shm/sem.loky-* /dev/shm/sem.mp-*
rm -rf "/home/kvcache"
mkdir -p "/home/kvcache"
# =========================================================

# ==================== Memcache�~E~M置 ========================
#echo 270000 > /proc/sys/vm/nr_hugepages
mount -o remount,size=512G /dev/shm
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/memfabric_hybrid/set_env.sh
source /usr/local/memcache_hybrid/set_env.sh

CONFIG_DIR=/usr/local/memcache_hybrid/latest/config
export MMC_META_CONFIG_PATH=${CONFIG_DIR}/mmc-meta.conf
export MMC_LOCAL_CONFIG_PATH=${CONFIG_DIR}/mmc-local.conf
export MMC_DIR_STORE_CONFIG_PATH="${CONFIG_DIR}/dir_store.conf"

MEM_PER_NPU="32"

sed -i "s#ock.mmc.local_service.dram.size.*#ock.mmc.local_service.dram.size = ${MEM_PER_NPU}GB#g" "${MMC_LOCAL_CONFIG_PATH}"
sed -i "s#ock.mmc.local_service.storage.size.*#ock.mmc.local_service.storage.size = 512GB#g" "${MMC_LOCAL_CONFIG_PATH}"
sed -i "s#ock.mmc.log_level.*#ock.mmc.log_level = error#g" "${MMC_LOCAL_CONFIG_PATH}"
sed -i "s#ock.mmc.local_service.protocol.*#ock.mmc.local_service.protocol = host_shm#g" "${MMC_LOCAL_CONFIG_PATH}"

sed -i "s#ock.mmc.log_level.*#ock.mmc.log_level = error#g" "${MMC_META_CONFIG_PATH}"
sed -i "s#ock.mmc.evict_threshold_high.*#ock.mmc.evict_threshold_high = 80#g" "${MMC_META_CONFIG_PATH}"
sed -i "s#ock.mmc.evict_threshold_low.*#ock.mmc.evict_threshold_low = 70#g" "${MMC_META_CONFIG_PATH}"

echo "Using conifg: ${MMC_LOCAL_CONFIG_PATH}"
# ===========================================================


# ========================�~P��~J�Meta信�~A�==================
python start_meta.py &


export ENABLE_TRIATTENTION=1
export TRIATTN_RUNTIME_KV_BUDGET=8192
export TRIATTN_RUNTIME_SPARSE_STATS_PATH=/softwarePlatform/z00872399/Longcontext_inference_acceleration/triattention/triattention/triattention/vllm/stats/qwen3_32b_int4_stats.pt
# ========================================================

# ==================== 模�~^~K信�~A� ============================
export Model_PATH=/softwarePlatform/z00872399/Qwen

MODEL_NAME="Qwen3-32B"
BASE_ARGS=(
    serve "${Model_PATH}/${MODEL_NAME}"
    --max-model-len 40960
    --served-model-name "${MODEL_NAME}"
    --tensor-parallel-size 8
    --data-parallel-size 1
    --block_size 128
    --distributed-executor-backend mp
    --trust-remote-code
    --port 8001
    --gpu_memory_utilization 0.9
    --no-enable-prefix-caching
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,12,16,32,48,64], "cudagraph_mode":"FULL_DECODE_ONLY"}'
    --kv-transfer-config '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","load_async":"true"}}'
)

# �~P��~J��~\~M�~J�
vllm "${BASE_ARGS[@]}"
