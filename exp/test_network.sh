#!/bin/bash
# Network connectivity test between two nodes
# Run on EACH node: ./test_network.sh <node_id> <peer_ip_list>
#
# Example:
#   Node A: ./test_network.sh 0 172.17.39.24,10.252.187.24,10.252.180.24
#   Node B: ./test_network.sh 1 10.252.143.123,10.252.171.15,10.252.147.59

NODE_ID=${1:?"Usage: $0 <node_id> <comma_separated_peer_ips>"}
PEER_IPS=${2:?"Usage: $0 <node_id> <comma_separated_peer_ips>"}
SHARED_DIR=${3:-/inspire/hdd/project/mianxianggpujiedian/261130135/sii-barrier/exp}
TEST_PORT=19876

echo "===== Network Connectivity Test (Node $NODE_ID) ====="
echo ""

# Show my interfaces
echo "--- My interfaces ---"
ip -4 addr show | grep -E "inet " | grep -v "127.0.0.1" | awk '{print $NF, $2}'
echo ""

# Test ping to each peer IP
echo "--- Ping tests ---"
IFS=',' read -ra IPS <<< "$PEER_IPS"
for ip in "${IPS[@]}"; do
    result=$(ping -c 3 -W 2 "$ip" 2>&1 | tail -1)
    if echo "$result" | grep -q "min/avg/max"; then
        latency=$(echo "$result" | awk -F'/' '{print $5}')
        echo "  PING $ip: OK (avg ${latency}ms)"
    else
        echo "  PING $ip: FAIL"
    fi
done
echo ""

# Test TCP connectivity: start listener, peer connects
echo "--- TCP tests (port $TEST_PORT) ---"

# Start a listener in background
for offset in 0 1 2; do
    port=$((TEST_PORT + NODE_ID * 10 + offset))
    timeout 30 nc -l -p "$port" -w 10 < /dev/null &>/dev/null &
done

# Signal readiness via shared file
touch "${SHARED_DIR}/.nettest_ready_${NODE_ID}"

# Wait for peer to be ready
peer_id=$((1 - NODE_ID))
echo "  Waiting for peer node $peer_id..."
while [ ! -f "${SHARED_DIR}/.nettest_ready_${peer_id}" ]; do sleep 0.5; done
sleep 2  # NFS sync

# Try connecting to peer's listeners
for i in "${!IPS[@]}"; do
    ip="${IPS[$i]}"
    port=$((TEST_PORT + peer_id * 10 + i))
    if nc -zv -w 5 "$ip" "$port" 2>&1 | grep -q "succeeded\|open\|Connected"; then
        echo "  TCP $ip:$port: OK"
    else
        echo "  TCP $ip:$port: FAIL"
    fi
done
echo ""

# Test NCCL-relevant: high ports
echo "--- High port test (NCCL uses ephemeral ports) ---"
for ip in "${IPS[@]}"; do
    # Try connecting to a random high port (will fail, but check if REJECT vs TIMEOUT)
    result=$(timeout 3 bash -c "echo '' | nc -w 2 $ip 45678 2>&1" || true)
    if echo "$result" | grep -q "refused"; then
        echo "  $ip:45678: REACHABLE (Connection refused = host reachable, port closed = OK)"
    elif echo "$result" | grep -q "timed out\|timeout"; then
        echo "  $ip:45678: UNREACHABLE (timeout = firewall/routing issue = BAD)"
    else
        echo "  $ip:45678: UNKNOWN ($result)"
    fi
done

# Cleanup
rm -f "${SHARED_DIR}/.nettest_ready_${NODE_ID}"
wait 2>/dev/null

echo ""
echo "===== Done ====="
