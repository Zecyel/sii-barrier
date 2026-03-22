#!/bin/bash

# Performance Analysis Script for Zero-CTA Barrier Pro
# This script runs comprehensive tests and generates performance reports

# Default parameters
NPROCS=${1:-8}
ITERS=${2:-100}
OUTPUT_DIR="performance_results"

# Create output directory
mkdir -p $OUTPUT_DIR

echo "========================================"
echo "Zero-CTA Barrier Pro Performance Analysis"
echo "========================================"
echo "Ranks: $NPROCS, Iterations: $ITERS"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Build the program if not already built
if [ ! -f "optimized_zero_cta_barrier" ]; then
    echo "Building program..."
    make build
    if [ $? -ne 0 ]; then
        echo "Build failed!"
        exit 1
    fi
fi

# Function to run test and capture output with timeout
run_test() {
    local algorithm=$1
    local scale=$2
    local output_file="$OUTPUT_DIR/algorithm_${algorithm}_scale_${scale}.txt"
    
    echo "Testing algorithm $algorithm with $scale ranks..."
    
    # Run the test with timeout (30 seconds) and capture output
    timeout 30s mpirun --allow-run-as-root -np $scale \
        --mca coll ^ucc,hcoll --mca btl tcp,self --mca pml ob1 \
        ./optimized_zero_cta_barrier $ITERS $algorithm 2>&1 | tee $output_file
    
    # Extract key metrics
    local avg_latency=$(grep "Global avg:" $output_file | awk '{print $3}')
    local min_latency=$(grep "Global min:" $output_file | awk '{print $3}')
    local p50_latency=$(grep "Global p50:" $output_file | awk '{print $3}')
    local p99_latency=$(grep "Global p99:" $output_file | awk '{print $3}')
    
    if [ -z "$avg_latency" ]; then
        echo "WARNING: No performance data found in output"
        echo "$algorithm,$scale,NODATA,NODATA,NODATA,NODATA" >> "$OUTPUT_DIR/summary.csv"
    else
        echo "$algorithm,$scale,$avg_latency,$min_latency,$p50_latency,$p99_latency" >> "$OUTPUT_DIR/summary.csv"
    fi
    
    echo ""
}

# Initialize summary file
echo "algorithm,scale,avg_latency,min_latency,p50_latency,p99_latency" > "$OUTPUT_DIR/summary.csv"

# Test all algorithms with different scales (skip algorithm 0 which causes hangs)
SCALES=(2 4 8 16)
ALGORITHMS=(1 2 3 4 5)  # Skip algorithm 0, add algorithm 5 (Adaptive)

# Algorithm names for reporting
declare -A ALG_NAMES=(
    [1]="Tree"
    [2]="Butterfly"
    [3]="Dissemination"
    [4]="Zero-CTA-IPC"
    [5]="Adaptive"
)

# Run tests
echo "Starting performance tests..."
echo "========================================"

for scale in "${SCALES[@]}"; do
    echo "=== Testing scale: $scale ranks ==="
    
    for alg in "${ALGORITHMS[@]}"; do
        if [ $scale -eq 2 ] && [ $alg -eq 2 ]; then
            # Skip butterfly for scale 2 (requires power of 2)
            continue
        fi
        
        run_test $alg $scale
    done
    
echo ""
done

# Generate summary report
echo "========================================"
echo "Performance Summary Report"
echo "========================================"

if [ -f "$OUTPUT_DIR/summary.csv" ]; then
    echo ""
    echo "Algorithm Performance Comparison (us):"
    echo "----------------------------------------"
    echo "Note: Algorithm 0 (Original Full Wait) skipped due to stability issues"
    echo ""
    
    # Group by algorithm and calculate averages
    for alg in "${ALGORITHMS[@]}"; do
        if [ $alg -eq 2 ]; then
            # Skip butterfly for non-power-of-2 scales
            continue
        fi
        
        alg_data=$(grep "^$alg," "$OUTPUT_DIR/summary.csv")
        if [ -n "$alg_data" ]; then
            echo "${ALG_NAMES[$alg]}:"
            echo "$alg_data" | awk -F, '{printf "  Scale %2d: avg=%6.1f, min=%6.1f, p50=%6.1f, p99=%6.1f\n", $2, $3, $4, $5, $6}'
        fi
    done
    
    echo ""
    echo "Detailed results saved to: $OUTPUT_DIR/"
    echo "Summary data: $OUTPUT_DIR/summary.csv"
    
    # Generate simple visualization
    echo ""
    echo "Average Latency by Algorithm (us):"
    echo "----------------------------------------"
    
    for alg in "${ALGORITHMS[@]}"; do
        if [ $alg -eq 2 ]; then
            continue
        fi
        
        avg_data=$(grep "^$alg," "$OUTPUT_DIR/summary.csv" | awk -F, '{sum+=$3; count++} END {if(count>0) printf "%.1f", sum/count}')
        if [ -n "$avg_data" ]; then
            printf "%-15s: %6.1f us\n" "${ALG_NAMES[$alg]}" "$avg_data"
        fi
    done
    
else
    echo "Error: No summary data found!"
fi

echo ""
echo "Analysis complete!"
echo "========================================"

# Make script executable
chmod +x $0