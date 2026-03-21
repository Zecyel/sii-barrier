#!/bin/bash
# Run all NCCL send/recv barrier algorithms at all scales (N=2..8)
# Usage: ./run_all_scales.sh [iters]

ITERS=${1:-100}
BINARY=./gpu_barrier_test
ALGOS="centralized tree dissemination butterfly tournament mcs allreduce"
TIMESTAMP=$(date +%Y%m%d-%H_%M)
CSV_FILE="results.csv"
LOG_FILE="${TIMESTAMP}.log"

# Build first
make build || exit 1

# Start logging (tee to both terminal and log file)
exec > >(tee -a "$LOG_FILE") 2>&1

echo "===== NCCL Barrier Benchmark ====="
echo "Iterations: $ITERS"
echo "Date: $(date)"
echo "Log file: $LOG_FILE"
echo ""

# CSV header
echo "algorithm,N,avg_us,min_us,max_us,p50_us,p99_us,rounds,total_msgs_theoretical" > "$CSV_FILE"

# Table header
printf "%-15s %4s %10s %10s %10s %10s %10s %8s\n" \
    "Algorithm" "N" "avg(us)" "min(us)" "max(us)" "p50(us)" "p99(us)" "msgs"
printf "%-15s %4s %10s %10s %10s %10s %10s %8s\n" \
    "----------" "---" "--------" "--------" "--------" "--------" "--------" "------"

for np in 2 3 4 5 6 7 8; do
    for algo in $ALGOS; do
        # Butterfly and tournament require power of 2
        if [ "$algo" = "butterfly" ] || [ "$algo" = "tournament" ]; then
            case $np in
                2|4|8) ;;
                *) continue ;;
            esac
        fi

        # Run and capture output (also log full output)
        echo "--- mpirun -np $np $algo ---" >> "$LOG_FILE.detail"
        output=$(mpirun --allow-run-as-root -np $np $BINARY $algo $ITERS 2>&1)
        echo "$output" >> "$LOG_FILE.detail"
        echo "" >> "$LOG_FILE.detail"
        rc=$?
        if [ $rc -ne 0 ]; then
            printf "%-15s %4d  FAILED\n" "$algo" $np
            continue
        fi

        # Parse global stats from rank 0 summary block
        avg=$(echo "$output" | grep "Global avg:" | awk '{print $3}')
        gmin=$(echo "$output" | grep "Global min:" | awk '{print $3}')
        gmax=$(echo "$output" | grep "Global max:" | awk '{print $3}')
        p50=$(echo "$output" | grep "Global p50:" | awk '{print $3}')
        p99=$(echo "$output" | grep "Global p99:" | awk '{print $3}')
        rounds=$(echo "$output" | grep "Rounds/barrier:" | awk '{print $2}')
        msgs=$(echo "$output" | grep "Total msgs/barrier" | grep -oP 'theoretical: \K[0-9]+')

        # Print table row
        printf "%-15s %4d %10s %10s %10s %10s %10s %8s\n" \
            "$algo" $np "$avg" "$gmin" "$gmax" "$p50" "$p99" "$msgs"

        # Append CSV
        echo "$algo,$np,$avg,$gmin,$gmax,$p50,$p99,$rounds,$msgs" >> "$CSV_FILE"
    done
done

echo ""
echo "Results saved to $CSV_FILE"
echo "Detailed log: $LOG_FILE.detail"
echo "Summary log:  $LOG_FILE"
