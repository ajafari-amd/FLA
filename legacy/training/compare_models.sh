#!/bin/bash
#
# Compare HyDRA2 and GatedDeltaNet models
# This script helps verify model configurations before training
#

echo "=========================================="
echo "Model Comparison Script"
echo "=========================================="
echo ""

# Check if we're in the right directory
if [ ! -f "run.py" ]; then
    echo "Error: Please run this script from the legacy/training directory"
    exit 1
fi

# Check if configs exist
echo "1. Checking configuration files..."
configs=("configs/hydra2_340M.json" "configs/gated_deltanet_340M.json")
for config in "${configs[@]}"; do
    if [ -f "$config" ]; then
        echo "   ✓ Found: $config"
    else
        echo "   ✗ Missing: $config"
        exit 1
    fi
done
echo ""

# Run parameter counting script
echo "2. Analyzing model parameters..."
echo "=========================================="
python3 check_model_params.py
echo ""

# Show training commands
echo "=========================================="
echo "3. Training Commands"
echo "=========================================="
echo ""
echo "To train HyDRA2:"
echo "   bash hydra2_run.sh"
echo ""
echo "To train GatedDeltaNet:"
echo "   bash gated_deltanet_run.sh"
echo ""
echo "To modify settings (example):"
echo "   bash hydra2_run.sh steps=40960 lr=5e-4 gpus=4"
echo ""

# Show monitoring info
echo "=========================================="
echo "4. Monitoring"
echo "=========================================="
echo ""
echo "Training logs will be available in:"
echo "   - exp/hydra2_340M-10B/"
echo "   - exp/gated_deltanet_340M-10B/"
echo ""
echo "Weights & Biases:"
echo "   - Project: fla"
echo "   - Runs will appear as: hydra2.hydra2_340M-10B and gated_deltanet.gated_deltanet_340M-10B"
echo ""

# Check dataset
echo "=========================================="
echo "5. Dataset Check"
echo "=========================================="
echo ""
if [ -d "data/HuggingFaceFW/fineweb-edu/sample-10BT/train" ]; then
    echo "   ✓ Dataset cache found: data/HuggingFaceFW/fineweb-edu/sample-10BT/train"
else
    echo "   ⚠ Dataset cache not found. It will be downloaded on first run."
    echo "     This may take significant time and disk space."
fi
echo ""

echo "=========================================="
echo "Setup verification complete!"
echo "=========================================="

